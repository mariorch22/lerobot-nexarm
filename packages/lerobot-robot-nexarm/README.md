# lerobot_robot_nexarm

LeRobot plugin for the Hiwonder NexArm: CommProtocol motor bus, `nexarm_follower` and
`nexarm_leader`. Installing it next to the pinned LeRobot makes `--robot.type=nexarm_follower`
and `--teleop.type=nexarm_leader` available in the standard CLIs.

`bus.py` is the vendor driver and stays byte-identical to the reviewed source. See the
repository [README](../../README.md) for installation, calibration and teleoperation.
