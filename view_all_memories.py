#!/usr/bin/env python3
"""View all memories stored in Casper's memory system"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from mem0 import Memory

def view_all_memories():
    """Display all memories from all users"""
    
    config = {
        "vector_store": {
            "provider": "chroma",
            "config": {
                "collection_name": "casper_memories",
                "path": str(Path(__file__).parent / "memory_db" / "chroma_db"),
            }
        },
        "graph_store": {
            "provider": "kuzu",
            "config": {
                "path": str(Path(__file__).parent / "memory_db" / "kuzu_graph.db"),
            }
        },
        "version": "v1.1"
    }
    
    try:
        memory = Memory.from_config(config)
        print("\n" + "="*80)
        print("CASPER MEMORY SYSTEM - ALL MEMORIES")
        print("="*80)
        
        # Try to get all memories - no user filter
        print("\n📊 Attempting to retrieve all memories...")
        
        # Method 1: Try getting all memories
        try:
            all_memories = memory.get_all()
            print(f"\n✅ Found {len(all_memories)} total memories\n")
            
            for idx, mem in enumerate(all_memories, 1):
                print(f"\n--- Memory {idx} ---")
                print(f"ID: {mem.get('id', 'N/A')}")
                print(f"User: {mem.get('user_id', 'N/A')}")
                print(f"Text: {mem.get('memory', mem.get('text', 'N/A'))}")
                print(f"Created: {mem.get('created_at', 'N/A')}")
                if 'metadata' in mem:
                    print(f"Metadata: {mem['metadata']}")
        except Exception as e:
            print(f"❌ Error getting all memories: {e}")
        
        # Method 2: Try specific users we know about
        known_users = ['S1', 'S2', 'S3', 'casper_user', 'casper_system', 'Sarah', 'Chamath']
        print("\n" + "="*80)
        print("📋 Checking known users...")
        print("="*80)
        
        for user_id in known_users:
            try:
                user_memories = memory.get_all(user_id=user_id)
                if user_memories:
                    print(f"\n👤 User: {user_id} ({len(user_memories)} memories)")
                    print("-" * 60)
                    for mem in user_memories:
                        print(f"  • {mem.get('memory', mem.get('text', 'N/A'))}")
            except Exception as e:
                print(f"⚠️  User {user_id}: {e}")
        
        # Method 3: Check graph relationships
        print("\n" + "="*80)
        print("🕸️  GRAPH RELATIONSHIPS")
        print("="*80)
        
        try:
            # Try to query the graph database directly
            import kuzu
            
            db_path = str(Path(__file__).parent / "memory_db" / "kuzu_graph.db")
            if os.path.exists(db_path):
                print(f"\n📂 Opening Kuzu database: {db_path}")
                
                db = kuzu.Database(db_path)
                conn = kuzu.Connection(db)
                
                # Query all nodes
                print("\n--- All Nodes ---")
                try:
                    result = conn.execute("MATCH (n) RETURN n LIMIT 50")
                    while result.has_next():
                        print(result.get_next())
                except Exception as e:
                    print(f"Query error: {e}")
                
                # Query all relationships
                print("\n--- All Relationships ---")
                try:
                    result = conn.execute("MATCH (a)-[r]->(b) RETURN a, r, b LIMIT 50")
                    while result.has_next():
                        print(result.get_next())
                except Exception as e:
                    print(f"Query error: {e}")
                
                conn.close()
            else:
                print(f"❌ Kuzu database not found at: {db_path}")
                
        except ImportError:
            print("⚠️  Kuzu not available for direct querying")
        except Exception as e:
            print(f"❌ Error accessing graph: {e}")
        
        # Method 4: Check ChromaDB directly
        print("\n" + "="*80)
        print("🗄️  CHROMADB COLLECTIONS")
        print("="*80)
        
        try:
            import chromadb
            
            chroma_path = str(Path(__file__).parent / "memory_db" / "chroma_db")
            if os.path.exists(chroma_path):
                print(f"\n📂 Opening ChromaDB: {chroma_path}")
                
                client = chromadb.PersistentClient(path=chroma_path)
                collections = client.list_collections()
                
                print(f"\nFound {len(collections)} collection(s):")
                for coll in collections:
                    print(f"\n📦 Collection: {coll.name}")
                    count = coll.count()
                    print(f"   Documents: {count}")
                    
                    if count > 0:
                        # Get all documents
                        results = coll.get(limit=100)
                        print(f"\n   Documents:")
                        for idx, (doc_id, doc, metadata) in enumerate(zip(
                            results['ids'], 
                            results['documents'], 
                            results['metadatas']
                        ), 1):
                            print(f"\n   [{idx}] ID: {doc_id}")
                            print(f"       Text: {doc}")
                            print(f"       Metadata: {metadata}")
            else:
                print(f"❌ ChromaDB not found at: {chroma_path}")
                
        except ImportError:
            print("⚠️  ChromaDB not available for direct querying")
        except Exception as e:
            print(f"❌ Error accessing ChromaDB: {e}")
        
        print("\n" + "="*80 + "\n")
        
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    view_all_memories()
