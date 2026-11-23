import asyncio

from churchtranslate.monitoring.connectivity import ConnectivityMonitor


async def _server():
    srv = await asyncio.start_server(lambda r, w: w.close(), "127.0.0.1", 0)
    return srv, srv.sockets[0].getsockname()[1]


async def test_online_when_a_target_accepts_connections():
    srv, port = await _server()
    async with srv:
        mon = ConnectivityMonitor([("127.0.0.1", 1), ("127.0.0.1", port)], timeout_s=1)
        status, changed = await mon.check_once()
        assert status.state == "online" and changed and status.latency_ms is not None


async def test_offline_requires_consecutive_failures_after_being_online():
    srv, port = await _server()
    mon = ConnectivityMonitor([("127.0.0.1", port)], timeout_s=0.5, failures_to_offline=2)
    async with srv:
        await mon.check_once()
    srv.close()
    await srv.wait_closed()
    status, changed = await mon.check_once()
    assert status.state == "online" and not changed  # one failure is tolerated
    status, changed = await mon.check_once()
    assert status.state == "offline" and changed
