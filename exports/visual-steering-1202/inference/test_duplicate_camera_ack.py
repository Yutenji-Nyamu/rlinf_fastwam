from agent_observation import install_compact_mcp_results
from rpent.planner.utils import http_mcp_server
from rpent.tools import ToolResult

def test_only_identical_registration_ack_omits_images(monkeypatch):
    monkeypatch.setattr(http_mcp_server,'mcp_result',lambda r:r)
    install_compact_mcp_results()
    send=http_mcp_server.mcp_result
    observe=ToolResult(data={'current':'observation'},images=[b'camera'])
    registered=ToolResult(data={'registered':True,'source_sha256':'a'},images=[b'camera'])
    assert send(observe).images==[b'camera']
    assert not send(registered).images
    assert send(registered).images==[b'camera']
    assert send(observe).images==[b'camera']
    changed=ToolResult(data=registered.data,images=[b'changed'])
    assert send(changed).images==[b'changed']
