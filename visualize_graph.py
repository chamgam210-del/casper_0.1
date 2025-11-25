"""
Graph Memory Visualizer - Interactive HTML Network Diagram
===========================================================
Creates an interactive visualization of the Kuzu memory graph using vis.js
"""

import logging
from pathlib import Path
from dotenv import load_dotenv
import json

# Load environment variables
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def visualize_graph():
    """Generate an interactive HTML visualization of the memory graph."""
    try:
        import kuzu
        
        # Connect to Kuzu database
        db_path = "/home/chamz210/casper_0.3/casper/memory_db/kuzu_graph.db"
        logger.info(f"Connecting to Kuzu: {db_path}")
        
        db = kuzu.Database(db_path)
        conn = kuzu.Connection(db)
        
        # Get all nodes
        logger.info("Fetching nodes...")
        nodes_query = """
            MATCH (n:Entity)
            RETURN n.id AS id, n.name AS name, n.user_id AS user_id, n.mentions AS mentions
            ORDER BY n.id
        """
        nodes_result = conn.execute(nodes_query)
        nodes_data = []
        while nodes_result.has_next():
            row = nodes_result.get_next()
            nodes_data.append({
                'id': row[0],
                'name': row[1],
                'user_id': row[2],
                'mentions': row[3]
            })
        
        # Get all relationships
        logger.info("Fetching relationships...")
        rels_query = """
            MATCH (a:Entity)-[r:CONNECTED_TO]->(b:Entity)
            RETURN a.id AS source_id, a.name AS source_name, 
                   r.name AS rel_name, 
                   b.id AS target_id, b.name AS target_name
        """
        rels_result = conn.execute(rels_query)
        rels_data = []
        while rels_result.has_next():
            row = rels_result.get_next()
            rels_data.append({
                'source_id': row[0],
                'source_name': row[1],
                'rel_name': row[2],
                'target_id': row[3],
                'target_name': row[4]
            })
        
        # Build vis.js data structures
        nodes = []
        edges = []
        user_ids_set = set()  # Track unique user IDs
        
        # Color mapping for different users
        user_colors = {
            'S1': '#FF6B6B',  # Red
            'S2': '#4ECDC4',  # Teal
            'S3': '#95E1D3',  # Mint
            'S4': '#F38181',  # Pink
            'S5': '#AA96DA',  # Purple
            'S6': '#FCBAD3',  # Light pink
            'casper_user': '#95A5A6',  # Gray (system default)
            'system': '#95A5A6'  # Gray
        }
        
        # Process nodes
        for row in nodes_data:
            node_id = row['id']
            name = row['name'] or f"node_{node_id}"
            user_id = row['user_id'] or 'system'
            mentions = row['mentions'] or 0
            
            # Track unique user IDs
            user_ids_set.add(user_id)
            
            # Determine color based on user_id
            color = user_colors.get(user_id, '#95A5A6')
            
            # Size based on mentions
            size = 10 + (mentions * 2)
            
            # Special formatting for main user entities
            if name.startswith('user_id:'):
                size = 30
                color = user_colors.get(user_id, '#95A5A6')
                title = f"{name}\nUser: {user_id}\nMentions: {mentions}"
            else:
                title = f"{name}\nUser: {user_id}\nMentions: {mentions}"
            
            nodes.append({
                'id': node_id,
                'label': name,
                'title': title,
                'color': color,
                'size': size,
                'font': {'size': 12}
            })
        
        # Process edges
        for row in rels_data:
            source = row['source_id']
            target = row['target_id']
            rel_name = row['rel_name'] or 'connected'
            
            edges.append({
                'from': source,
                'to': target,
                'label': rel_name,
                'arrows': 'to',
                'title': f"{row['source_name']} --[{rel_name}]--> {row['target_name']}",
                'font': {'size': 10, 'align': 'middle'}
            })
        
        # Generate HTML
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Casper Memory Graph Visualization</title>
    <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <style type="text/css">
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: #1a1a1a;
            color: #fff;
        }}
        
        #header {{
            text-align: center;
            margin-bottom: 20px;
        }}
        
        h1 {{
            color: #4ECDC4;
            margin: 0;
            padding: 10px;
        }}
        
        #stats {{
            background: #2a2a2a;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-around;
            flex-wrap: wrap;
        }}
        
        .stat {{
            margin: 10px;
        }}
        
        .stat-label {{
            color: #95A5A6;
            font-size: 12px;
        }}
        
        .stat-value {{
            color: #4ECDC4;
            font-size: 24px;
            font-weight: bold;
        }}
        
        #legend {{
            background: #2a2a2a;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }}
        
        .legend-item {{
            display: inline-block;
            margin: 5px 15px;
        }}
        
        .legend-color {{
            display: inline-block;
            width: 20px;
            height: 20px;
            border-radius: 50%;
            margin-right: 5px;
            vertical-align: middle;
        }}
        
        #mynetwork {{
            width: 100%;
            height: 700px;
            border: 1px solid #444;
            border-radius: 8px;
            background: #2a2a2a;
        }}
        
        #controls {{
            margin-top: 20px;
            text-align: center;
        }}
        
        button {{
            background: #4ECDC4;
            color: #1a1a1a;
            border: none;
            padding: 10px 20px;
            margin: 5px;
            border-radius: 5px;
            cursor: pointer;
            font-size: 14px;
            font-weight: bold;
        }}
        
        button:hover {{
            background: #45B8B0;
        }}
    </style>
</head>
<body>
    <div id="header">
        <h1>🧠 Casper Memory Graph Visualization</h1>
    </div>
    
    <div id="stats">
        <div class="stat">
            <div class="stat-label">Total Nodes</div>
            <div class="stat-value">{len(nodes)}</div>
        </div>
        <div class="stat">
            <div class="stat-label">Total Relationships</div>
            <div class="stat-value">{len(edges)}</div>
        </div>
        <div class="stat">
            <div class="stat-label">Unique Users</div>
            <div class="stat-value">{len(user_ids_set)}</div>
        </div>
    </div>
    
    <div id="legend">
        <strong>Speaker Legend:</strong>
        <div class="legend-item">
            <span class="legend-color" style="background: #FF6B6B;"></span>
            <span>S1 (Chamath)</span>
        </div>
        <div class="legend-item">
            <span class="legend-color" style="background: #4ECDC4;"></span>
            <span>S2 (Sarah)</span>
        </div>
        <div class="legend-item">
            <span class="legend-color" style="background: #95E1D3;"></span>
            <span>S3</span>
        </div>
        <div class="legend-item">
            <span class="legend-color" style="background: #F38181;"></span>
            <span>S4 (Richards)</span>
        </div>
        <div class="legend-item">
            <span class="legend-color" style="background: #AA96DA;"></span>
            <span>S5</span>
        </div>
        <div class="legend-item">
            <span class="legend-color" style="background: #FCBAD3;"></span>
            <span>S6</span>
        </div>
    </div>
    
    <div id="mynetwork"></div>
    
    <div id="controls">
        <button onclick="network.fit();">Fit View</button>
        <button onclick="togglePhysics();">Toggle Physics</button>
        <button onclick="network.stabilize();">Stabilize</button>
    </div>
    
    <script type="text/javascript">
        // Create network data
        var nodes = new vis.DataSet({json.dumps(nodes, indent=8)});
        
        var edges = new vis.DataSet({json.dumps(edges, indent=8)});
        
        // Create network
        var container = document.getElementById('mynetwork');
        var data = {{
            nodes: nodes,
            edges: edges
        }};
        
        var options = {{
            nodes: {{
                shape: 'dot',
                scaling: {{
                    min: 10,
                    max: 30
                }},
                font: {{
                    size: 12,
                    color: '#ffffff'
                }},
                borderWidth: 2,
                shadow: true
            }},
            edges: {{
                width: 2,
                color: {{
                    color: '#848484',
                    highlight: '#4ECDC4',
                    hover: '#4ECDC4'
                }},
                arrows: {{
                    to: {{
                        enabled: true,
                        scaleFactor: 0.5
                    }}
                }},
                smooth: {{
                    type: 'continuous',
                    roundness: 0.5
                }},
                font: {{
                    color: '#ffffff',
                    size: 10,
                    strokeWidth: 3,
                    strokeColor: '#2a2a2a'
                }}
            }},
            physics: {{
                enabled: true,
                barnesHut: {{
                    gravitationalConstant: -8000,
                    centralGravity: 0.3,
                    springLength: 200,
                    springConstant: 0.04,
                    damping: 0.09,
                    avoidOverlap: 0.1
                }},
                stabilization: {{
                    enabled: true,
                    iterations: 1000,
                    updateInterval: 25
                }}
            }},
            interaction: {{
                hover: true,
                tooltipDelay: 100,
                zoomView: true,
                dragView: true
            }}
        }};
        
        var network = new vis.Network(container, data, options);
        
        var physicsEnabled = true;
        function togglePhysics() {{
            physicsEnabled = !physicsEnabled;
            network.setOptions({{ physics: {{ enabled: physicsEnabled }} }});
        }}
        
        // Highlight connected nodes on click
        network.on("click", function (params) {{
            if (params.nodes.length > 0) {{
                var nodeId = params.nodes[0];
                var connectedNodes = network.getConnectedNodes(nodeId);
                var connectedEdges = network.getConnectedEdges(nodeId);
                
                // Highlight logic
                console.log('Selected node:', nodeId);
                console.log('Connected nodes:', connectedNodes);
            }}
        }});
        
        // Log when stabilization is done
        network.on("stabilizationIterationsDone", function () {{
            console.log("Graph stabilization complete");
            network.setOptions({{ physics: false }});
        }});
    </script>
</body>
</html>
"""
        
        # Write HTML file
        output_file = Path(__file__).parent / "memory_graph_visualization.html"
        output_file.write_text(html_content)
        
        logger.info("="*70)
        logger.info("✅ Graph visualization created!")
        logger.info(f"📄 File: {output_file}")
        logger.info(f"📊 Nodes: {len(nodes)}, Edges: {len(edges)}")
        logger.info("")
        logger.info("🌐 To view: Open the HTML file in your browser")
        logger.info(f"   file://{output_file.absolute()}")
        logger.info("="*70)
        
        return str(output_file)
        
    except Exception as e:
        logger.error(f"❌ Error creating visualization: {e}", exc_info=True)
        return None


if __name__ == "__main__":
    visualize_graph()
