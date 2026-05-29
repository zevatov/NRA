"""
🌐 Model Context Protocol (MCP) Server for Neural Ready Archive (NRA).
Allows AI Agents to interact with NRA archives locally via the MCP tool specification.
"""

import os
import sys
import json
import base64
import traceback
from typing import Dict, Any, List

# Ensure we can import nra and nra_datasets
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import nra
except ImportError:
    # If not built, notify in stderr but keep going to avoid immediate crash
    print("[NRA-MCP] Warning: 'nra' core binary module not imported. Build it using maturin.", file=sys.stderr)

def log(msg: str):
    """Write debug logs to stderr (stdout is strictly reserved for JSON-RPC)."""
    print(f"[NRA-MCP-LOG] {msg}", file=sys.stderr, flush=True)

def handle_nra_manifest(arguments: Dict[str, Any]) -> Dict[str, Any]:
    archive_path = arguments.get("archive_path")
    if not archive_path:
        return {"content": [{"type": "text", "text": "Error: Missing 'archive_path' argument."}], "isError": True}
        
    archive_path = os.path.abspath(archive_path)
    if not os.path.exists(archive_path):
        return {"content": [{"type": "text", "text": f"Error: Archive file not found at '{archive_path}'"}], "isError": True}
        
    try:
        archive = nra.BetaArchive(archive_path)
        file_ids = archive.file_ids()
        
        summary = {
            "archive_path": archive_path,
            "archive_type": "BETA Archive (CDC Dedup / Solid compressed)",
            "total_files": len(archive),
            "sample_file_ids": file_ids[:15],
            "has_more_files": len(file_ids) > 15,
            "metrics": archive.metrics() if hasattr(archive, "metrics") else {}
        }
        
        text_response = (
            f"📦 NRA Archive: {os.path.basename(archive_path)}\n"
            f"📍 Path: {archive_path}\n"
            f"🔢 Total Files: {summary['total_files']}\n"
            f"🛠️ Format: {summary['archive_type']}\n\n"
            f"📄 Sample File IDs (up to 15):\n" + "\n".join(f"  - {fid}" for fid in summary['sample_file_ids'])
        )
        if summary["has_more_files"]:
            text_response += f"\n  ... and {len(file_ids) - 15} more files."
            
        return {"content": [{"type": "text", "text": text_response}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": f"Error opening archive: {str(e)}\n{traceback.format_exc()}"}], "isError": True}

def handle_nra_extract(arguments: Dict[str, Any]) -> Dict[str, Any]:
    archive_path = arguments.get("archive_path")
    file_id = arguments.get("file_id")
    dest_path = arguments.get("dest_path")
    
    if not archive_path or not file_id:
        return {"content": [{"type": "text", "text": "Error: Missing 'archive_path' or 'file_id' argument."}], "isError": True}
        
    archive_path = os.path.abspath(archive_path)
    if not os.path.exists(archive_path):
        return {"content": [{"type": "text", "text": f"Error: Archive not found at '{archive_path}'"}], "isError": True}
        
    try:
        archive = nra.BetaArchive(archive_path)
        try:
            raw_bytes = archive.read_file(file_id)
        except KeyError:
            return {"content": [{"type": "text", "text": f"Error: File '{file_id}' not found in archive."}], "isError": True}
            
        if dest_path:
            dest_path = os.path.abspath(dest_path)
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            with open(dest_path, "wb") as f:
                f.write(raw_bytes)
            return {"content": [{"type": "text", "text": f"✅ Successfully extracted '{file_id}' ({len(raw_bytes)} bytes) and saved to '{dest_path}'."}]}
            
        # Try decoding as text
        try:
            text_content = raw_bytes.decode("utf-8")
            return {"content": [{"type": "text", "text": text_content}]}
        except UnicodeDecodeError:
            # Return as base64 or info
            b64_content = base64.b64encode(raw_bytes).decode("utf-8")
            return {
                "content": [
                    {"type": "text", "text": f"Binary file: '{file_id}' ({len(raw_bytes)} bytes). Exposing base64 content below."},
                    {"type": "text", "text": b64_content}
                ]
            }
            
    except Exception as e:
        return {"content": [{"type": "text", "text": f"Error extracting file: {str(e)}"}], "isError": True}

def handle_nra_search(arguments: Dict[str, Any]) -> Dict[str, Any]:
    archive_path = arguments.get("archive_path")
    query = arguments.get("query", "")
    top_k = arguments.get("top_k", 10)
    
    if not archive_path:
        return {"content": [{"type": "text", "text": "Error: Missing 'archive_path' argument."}], "isError": True}
        
    archive_path = os.path.abspath(archive_path)
    if not os.path.exists(archive_path):
        return {"content": [{"type": "text", "text": f"Error: Archive not found at '{archive_path}'"}], "isError": True}
        
    try:
        archive = nra.BetaArchive(archive_path)
        file_ids = archive.file_ids()
        
        # Substring filtering
        matched = [fid for fid in file_ids if query.lower() in fid.lower()]
        
        # Limit to top_k
        results = matched[:top_k]
        
        text_response = (
            f"🔍 Substring Search Results for '{query}' (found {len(matched)} matches):\n" +
            "\n".join(f"  - {fid}" for fid in results)
        )
        if len(matched) > top_k:
            text_response += f"\n  ... and {len(matched) - top_k} more matches."
            
        return {"content": [{"type": "text", "text": text_response}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": f"Error performing search: {str(e)}"}], "isError": True}

def main():
    log("NRA MCP Server starting...")
    
    # Standard MCP tool configurations
    tools_list = [
        {
            "name": "nra_manifest",
            "description": "View metadata, statistics, and file lists of a local NRA archive (.nra file).",
            "inputSchema": {
              "type": "object",
              "properties": {
                "archive_path": {
                  "type": "string",
                  "description": "Absolute path to the local .nra archive file."
                }
              },
              "required": ["archive_path"]
            }
        },
        {
            "name": "nra_extract",
            "description": "Extract a file from a local NRA archive by its file ID. Can return text content or save to a local destination path.",
            "inputSchema": {
              "type": "object",
              "properties": {
                "archive_path": {
                  "type": "string",
                  "description": "Absolute path to the local .nra archive file."
                },
                "file_id": {
                  "type": "string",
                  "description": "The exact ID (path/name) of the file inside the archive."
                },
                "dest_path": {
                  "type": "string",
                  "description": "Optional absolute path to save the extracted file locally."
                }
              },
              "required": ["archive_path", "file_id"]
            }
        },
        {
            "name": "nra_search",
            "description": "Search for files within a local NRA archive matching a query string.",
            "inputSchema": {
              "type": "object",
              "properties": {
                "archive_path": {
                  "type": "string",
                  "description": "Absolute path to the local .nra archive file."
                },
                "query": {
                  "type": "string",
                  "description": "Substring search query."
                },
                "top_k": {
                  "type": "integer",
                  "description": "Number of results to return (default: 10)."
                }
              },
              "required": ["archive_path", "query"]
            }
        }
    ]
    
    # Event loop to handle JSON-RPC messages from stdin line-by-line
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
                
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                log("Error decoding JSON request")
                continue
                
            if "id" not in request:
                # Notification, ignore or log
                log(f"Received notification: {request.get('method')}")
                continue
                
            msg_id = request["id"]
            method = request.get("method")
            params = request.get("params", {})
            
            response = {"jsonrpc": "2.0", "id": msg_id}
            
            if method == "initialize":
                response["result"] = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "nra-mcp-server",
                        "version": "1.0.0"
                    }
                }
            elif method == "tools/list":
                response["result"] = {"tools": tools_list}
            elif method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments", {})
                
                log(f"Calling tool: {tool_name}")
                if tool_name == "nra_manifest":
                    response["result"] = handle_nra_manifest(arguments)
                elif tool_name == "nra_extract":
                    response["result"] = handle_nra_extract(arguments)
                elif tool_name == "nra_search":
                    response["result"] = handle_nra_search(arguments)
                else:
                    response["error"] = {
                        "code": -32601,
                        "message": f"Method not found: {tool_name}"
                    }
            elif method == "ping":
                response["result"] = {}
            else:
                response["error"] = {
                    "code": -32601,
                    "message": f"Method not found: {method}"
                }
                
            # Write JSON-RPC response to stdout
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
            
    except KeyboardInterrupt:
        log("NRA MCP Server interrupted, shutting down.")
    except Exception as e:
        log(f"Critical error in MCP server: {str(e)}\n{traceback.format_exc()}")

if __name__ == "__main__":
    main()
