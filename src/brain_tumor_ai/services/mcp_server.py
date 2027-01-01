"""Read-only MCP tools; optional dependency: mcp[cli]."""
from mcp.server.fastmcp import FastMCP
from brain_tumor_ai.services.models import inventory
mcp=FastMCP('brain-council')
@mcp.tool()
def list_available_models()->list[dict]:
    """List model artifact names and availability without exposing file contents."""
    return inventory()
if __name__=='__main__':mcp.run()
