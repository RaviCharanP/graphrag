"""
neo4j_client.py
---------------
Manages Neo4j database connection.
Provides a reusable driver instance for graph operations.
"""

import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


class Neo4jClient:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI",      "bolt://localhost:7687"),
            auth=(
                os.getenv("NEO4J_USER",     "neo4j"),
                os.getenv("NEO4J_PASSWORD", "graphrag123")
            )
        )

    def verify(self):
        self.driver.verify_connectivity()
        return True

    def close(self):
        self.driver.close()

    def run(self, query: str, parameters: dict = None):
        with self.driver.session() as session:
            result = session.run(query, parameters or {})
            return result.data()

    def run_write(self, query: str, parameters: dict = None):
        with self.driver.session() as session:
            result = session.execute_write(
                lambda tx: tx.run(query, parameters or {}).data()
            )
            return result


if __name__ == "__main__":
    client = Neo4jClient()
    try:
        client.verify()
        print("✅ Neo4j connected successfully")
    except Exception as e:
        print(f"❌ Neo4j connection failed: {e}")
    finally:
        client.close()