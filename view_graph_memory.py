"""
Kuzu Graph Memory Viewer
=========================
Visualizes graph memory structure from Kuzu database.
"""

import logging
from pathlib import Path
from dotenv import load_dotenv
from mem0 import Memory
from collections import defaultdict

# Load environment variables
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Silence verbose logging
logging.getLogger("mem0").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)


def view_kuzu_graph(user_id: str = "casper_user"):
    """View graph relationships from Kuzu database."""
    
    logger.info("Initializing Mem0 with Kuzu graph store...")
    
    # Initialize Mem0 with Kuzu graph store
    config = {
        "vector_store": {
            "provider": "chroma",
            "config": {
                "collection_name": "casper_memories",
                "path": "/home/chamz210/casper_0.3/casper/memory_db/chroma_db",
            }
        },
        "graph_store": {
            "provider": "kuzu",
            "config": {
                "db": "/home/chamz210/casper_0.3/casper/memory_db/kuzu_graph.db"
            }
        },
        "embedder": {
            "provider": "openai",
            "config": {"model": "text-embedding-3-small"}
        },
        "llm": {
            "provider": "openai",
            "config": {"model": "gpt-4o-mini"}
        },
        "history_db_path": "/home/chamz210/casper_0.3/casper/memory_db/mem0_history.db",
    }
    
    memory = Memory.from_config(config_dict=config)
    
    # Fetch all memories
    logger.info(f"Fetching memories for user: {user_id}")
    result = memory.get_all(user_id=user_id)
    
    memories = result.get('results', [])
    
    print("\n" + "="*70)
    print("KUZU GRAPH MEMORY VISUALIZATION")
    print("="*70)
    
    # Collect graph data from memory results
    all_relations = []
    entities = set()
    
    # Check each memory for graph data
    for mem in memories:
        if isinstance(mem, dict):
            # Method 1: Check 'graph' field in memory
            if 'graph' in mem:
                graph_data = mem['graph']
                if 'entities' in graph_data:
                    for entity in graph_data['entities']:
                        entities.add(entity)
                if 'relations' in graph_data:
                    all_relations.extend(graph_data['relations'])
            
            # Method 2: Check metadata
            metadata = mem.get('metadata', {})
            if metadata and metadata.get('entities'):
                for entity in metadata['entities']:
                    entities.add(entity)
            if metadata and metadata.get('relations'):
                all_relations.extend(metadata['relations'])
    
    # Check top-level relations in result
    if result.get('relations'):
        all_relations.extend(result['relations'])
    
    print(f"\n📊 Statistics:")
    print(f"   Total Memories: {len(memories)}")
    print(f"   Unique Entities: {len(entities)}")
    print(f"   Relationships: {len(all_relations)}")
    
    # Display relationships
    if all_relations:
        print(f"\n🔗 All Relationships:")
        print("="*70)
        for rel in all_relations:
            if isinstance(rel, dict):
                source = rel.get('source', 'unknown')
                relationship = rel.get('relationship', rel.get('relation', 'unknown'))
                destination = rel.get('destination', rel.get('target', 'unknown'))
                print(f"   {source} --[{relationship}]--> {destination}")
    else:
        print(f"\n⚠️  No graph relationships found in memory.get_all() results.")
        print(f"\n🔍 Attempting direct Kuzu database access...")
        
        # Try to access Kuzu directly
        try:
            import kuzu
            db_path = "/home/chamz210/casper_0.3/casper/memory_db/kuzu_graph.db"
            db = kuzu.Database(db_path)
            conn = kuzu.Connection(db)
            
            # List all tables/node types
            try:
                tables_result = conn.execute("CALL SHOW_TABLES() RETURN *;")
                tables = tables_result.get_all()
                print(f"\n📋 Kuzu Tables: {tables}")
            except Exception as e:
                logger.debug(f"Could not list tables: {e}")
            
            # Try to query all nodes with specific properties (no embeddings)
            try:
                nodes_result = conn.execute("""
                    MATCH (n:Entity) 
                    RETURN n.id, n.name, n.user_id, n.mentions, n.created 
                    LIMIT 100
                """)
                nodes = nodes_result.get_all()
                
                print(f"\n📦 Kuzu Entity Nodes ({len(nodes)}):")
                print(f"{'ID':<6} {'Name':<30} {'User ID':<15} {'Mentions':<10} {'Created'}")
                print("-" * 90)
                for row in nodes:
                    node_id, name, user_id, mentions, created = row
                    # Format created timestamp
                    created_str = str(created)[:19] if created else 'N/A'
                    print(f"{node_id:<6} {name[:28]:<30} {user_id or 'N/A':<15} {mentions or 0:<10} {created_str}")
                
            except Exception as e:
                logger.error(f"Error querying nodes: {e}")
            
            # Try to query all relationships
            try:
                rels_result = conn.execute("MATCH (a)-[r]->(b) RETURN a, r, b LIMIT 100")
                rels = rels_result.get_all()
                
                print(f"\n🔗 Kuzu Relationships ({len(rels)}):")
                for i, rel in enumerate(rels, 1):
                    # rel is a tuple: (source_node, relationship, dest_node)
                    if len(rel) >= 3:
                        source = rel[0]
                        relationship = rel[1]
                        dest = rel[2]
                        
                        # Extract entity names from nodes
                        source_name = source.get('name', 'unknown') if isinstance(source, dict) else str(source)
                        dest_name = dest.get('name', 'unknown') if isinstance(dest, dict) else str(dest)
                        rel_name = relationship.get('name', 'unknown') if isinstance(relationship, dict) else str(relationship)
                        
                        print(f"   {i}. {source_name} --[{rel_name}]--> {dest_name}")
                    
            except Exception as e:
                logger.error(f"Error querying relationships: {e}")
                
        except ImportError:
            logger.error("Kuzu package not installed. Install with: pip install kuzu")
        except Exception as e:
            logger.error(f"Error accessing Kuzu directly: {e}", exc_info=True)
    
    # Display entities
    if entities:
        print(f"\n👥 All Entities:")
        print("="*70)
        for entity in sorted(entities):
            # Count connections
            outgoing = len([r for r in all_relations if r.get('source') == entity])
            incoming = len([r for r in all_relations if r.get('destination', r.get('target')) == entity])
            print(f"   • {entity} (→{outgoing} relationships, ←{incoming} connections)")
    
    # Sample memories
    print(f"\n📝 Sample Memories:")
    print("="*70)
    for i, mem in enumerate(memories[:5], 1):  # Show first 5
        print(f"\n[{i}] {mem.get('memory', 'N/A')}")
        
        # Show graph data if present
        if 'graph' in mem:
            graph = mem['graph']
            if graph.get('entities'):
                print(f"    Entities: {graph.get('entities', [])}")
            if graph.get('relations'):
                print(f"    Relations:")
                for rel in graph.get('relations', []):
                    print(f"      → {rel.get('source')} --[{rel.get('relationship')}]--> {rel.get('destination')}")
    
    if len(memories) > 5:
        print(f"\n   ... and {len(memories) - 5} more memories")
    
    print("\n" + "="*70)


def main():
    import sys
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python view_graph_memory.py view              # View Kuzu graph memory")
        print("  python view_graph_memory.py view <user_id>    # View for specific user")
        print()
        sys.exit(1)

    command = sys.argv[1].lower()
    user_id = sys.argv[2] if len(sys.argv) > 2 else "casper_user"

    if command == "view":
        view_kuzu_graph(user_id)
    else:
        print(f"Unknown command: {command}")
        print("Valid commands: view")
        sys.exit(1)


if __name__ == "__main__":
    main()
