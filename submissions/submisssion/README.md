# Indoor M4E live submission

Set DRONE_TEAM_TOKEN in the PowerShell environment and replace SESSION_ID.

```powershell
python solution.py --server http://127.0.0.1:20201 --session SESSION_ID --source rtsp://127.0.0.1:8554/m4e --weights models/best_detector.pt --calibration venue.json --device cpu
```

The program reads video over RTSP, reads telemetry from PA2 /status, and
posts target packets to /api/indoor/submit_target. Evidence is saved in outbox/.

The new floor strategy is the default. Configure profiles, api_floor_map,
and an ACTIVE mission in venue.json before use. Supply --scan-mission
mission.json to update the mission during the run. To use the geometry
floor strategy instead, add --floor-strategy old.
