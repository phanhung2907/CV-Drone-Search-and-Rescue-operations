"""Exercise the simulator over HTTP using the real submission client."""
import argparse
import asyncio
import io
import json
from pathlib import Path
import sys
import tempfile
import time

from aiohttp import web
from PIL import Image

from pa2_server import make_app


async def check(submission):
    sys.path.insert(0, str(submission))
    from indoor_client import ApiError, IndoorClient, make_packet

    async def expect_error(client, packet, code):
        try:
            await client.submit(packet)
        except ApiError as exc:
            assert exc.status == code, (exc.status, code)
            return exc
        raise AssertionError(f"Expected HTTP {code}")

    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        output = Path(tmp)
        app = make_app("test-session", "test-token", 30, output, quota=1)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = runner.addresses[0][1]
            url = f"http://127.0.0.1:{port}"
            async with IndoorClient(url, token="test-token") as client:
                status = await client.status("test-session")
                assert status["state"] == "RUNNING" and status["telemetry"]["t_server"] > 0
                with io.BytesIO() as image:
                    Image.new("RGB", (64, 64)).save(image, format="JPEG")
                    packet = make_packet(jpeg=image.getvalue(), session_id="test-session",
                                         submission_id="first", target_id="t1", frame_id="f1",
                                         captured_at_ms=int(time.time() * 1000), object_type="backpack",
                                         number=42, floor=1, direction="EAST", bbox=[1, 1, 30, 30])
                ack = await client.submit(packet)
                assert ack["status"] == "pending_review"
                assert await client.submit(packet) == ack
                await expect_error(client, dict(packet, number=43), 409)
                await expect_error(client, dict(packet, bbox=[0, 0, 99, 99]), 400)
                await expect_error(client, dict(packet, session_id="wrong-session"), 404)
                limit = await expect_error(client, dict(packet, submission_id="second"), 429)
                assert limit.retry_after == "15"
                await client.finish("test-session")
                await expect_error(client, dict(packet, submission_id="third"), 410)
                assert (await client.status("test-session"))["submissions_count"] == 1
            async with IndoorClient(url, token="wrong-token") as client:
                await expect_error(client, packet, 401)
            rows = (output / "received.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(rows) == 1 and json.loads(rows[0])["submission_id"] == "first"
            assert (output / "0001.jpg").is_file()
        finally:
            await runner.cleanup()
    print("PASS: telemetry, ACK, saved JPEG, duplicate retry, 400/401/404/409/410/429")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, default=Path(r"D:\submission_2"))
    asyncio.run(check(parser.parse_args().submission))
