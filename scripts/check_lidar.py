#!/usr/bin/env python3
"""Verify the LIDAR (remote point-cloud) sensor on one or more Spot robots.

Read-only: authenticates, looks for a PointCloudService in the robot directory,
then asks it for live point-cloud data and sanity-checks the result. Does NOT
take a lease, so it is safe to run while the robot is in active use.

This is the same thing GraphNav checks when uploading a LIDAR-recorded map: if no
PointCloudService is registered (or it returns no data) the robot is "not
configured for LIDAR" and map upload fails with IncompatibleSensorsError.

Usage:
    python3 check_lidar.py [config.yaml ...]

With no arguments it checks the two standard mounted configs:
    /root/spot_configs/spot_tusker.yaml
    /root/spot_configs/spot_gouger.yaml

Or via ros2 (after colcon build):
    ros2 run spot_multi check_lidar.py
"""
import sys
import time

import bosdyn.client
import yaml
from bosdyn.client.directory import DirectoryClient
from bosdyn.client.point_cloud import PointCloudClient

DEFAULT_CONFIGS = [
    "/root/spot_configs/spot_tusker.yaml",
    "/root/spot_configs/spot_gouger.yaml",
]


def load_cfg(path):
    with open(path) as f:
        p = yaml.safe_load(f)["/**"]["ros__parameters"]
    return p["hostname"], p["username"], p["password"]


def check_robot(cfg_path):
    host, user, pw = load_cfg(cfg_path)
    print("\n==== {}  (host={}) ====".format(cfg_path, host))
    sdk = bosdyn.client.create_standard_sdk("lidar-check")
    robot = sdk.create_robot(host)
    try:
        robot.authenticate(user, pw)
    except Exception as e:
        print("  [FAIL] authenticate: {}: {}".format(type(e).__name__, e))
        return False
    try:
        robot.time_sync.wait_for_sync(30)
    except Exception as e:
        print("  [WARN] time-sync not established ({}); continuing".format(type(e).__name__))

    # 1) Directory: is a PointCloudService registered at all?
    directory = robot.ensure_client(DirectoryClient.default_service_name)
    pcs = [s for s in directory.list() if "PointCloud" in s.type]
    if not pcs:
        print("  [FAIL] No PointCloudService registered in the robot directory.")
        print("         => the LIDAR point-cloud driver is not running on the Spot CORE,")
        print("            or the sensor is unpowered/disconnected.")
        return False
    print("  [ OK ] PointCloudService(s) registered: {}".format([s.name for s in pcs]))

    healthy = True
    for svc in pcs:
        # Allow ensure_client() to resolve this (possibly non-default) service name.
        sdk.register_service_client(PointCloudClient, service_name=svc.name)
        try:
            pc_client = robot.ensure_client(svc.name)
            sources = pc_client.list_point_cloud_sources()
        except Exception as e:
            print("  [FAIL] {}: could not list sources: {}: {}".format(svc.name, type(e).__name__, e))
            healthy = False
            continue
        names = [s.name for s in sources]
        print("  [ OK ] {}: sources = {}".format(svc.name, names))
        if not names:
            print("  [FAIL] {}: service is up but advertises no point-cloud sources.".format(svc.name))
            healthy = False
            continue

        # 2) Actually pull data and sanity-check it.
        try:
            responses = pc_client.get_point_cloud_from_sources(names)
        except Exception as e:
            print("  [FAIL] {}: get_point_cloud failed: {}: {}".format(svc.name, type(e).__name__, e))
            healthy = False
            continue
        for r in responses:
            pc = r.point_cloud
            n = pc.num_points
            acq = pc.source.acquisition_time
            acq_secs = acq.seconds + acq.nanos / 1e9
            verdict = "OK" if n >= 100 and len(pc.data) > 0 else "SUSPECT"
            if verdict != "OK":
                healthy = False
            print(
                "        [{}] source={!r} num_points={} data_bytes={} frame={!r} acq_robot_time={:.1f}".format(
                    verdict, pc.source.name, n, len(pc.data), pc.source.frame_name_sensor, acq_secs
                )
            )
    return healthy


def main():
    configs = sys.argv[1:] or DEFAULT_CONFIGS
    results = {cfg: check_robot(cfg) for cfg in configs}
    print("\n==== SUMMARY ====")
    all_ok = True
    for cfg, ok in results.items():
        print("  {}  {}".format("PASS" if ok else "FAIL", cfg))
        all_ok = all_ok and ok
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
