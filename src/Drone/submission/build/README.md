# Indoor M4E live submission

Set DRONE_TEAM_TOKEN in the PowerShell environment and replace SESSION_ID.

```powershell
python solution.py --server http://127.0.0.1:20201 --session SESSION_ID --source rtsp://127.0.0.1:8554/m4e --weights models/best_detector.pt --calibration venue.json --device cpu
```

The program reads video over RTSP, reads telemetry from PA2 /status, and
posts target packets to /api/indoor/submit_target. Evidence is saved in outbox/.

The new floor strategy takes priority when profiles, api_floor_map and an
ACTIVE mission yield a valid floor. The program uses the geometry estimate
when a telemetry pose is available and the scan has no result. It keeps
tracking and waits to submit when the floor or direction is still unknown.
Supply --scan-mission mission.json to update the mission during the run.
To use geometry for all floor estimates, add --floor-strategy old.

Progress logs show detections, tag matches, geometry fallbacks, queued
packets and server acknowledgments. The outbox contains each submitted
packet and the acknowledgment or error in sent.jsonl.
