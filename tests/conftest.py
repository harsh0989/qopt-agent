import os

import pytest
from pymongo import MongoClient

from qopt.clone import clone_db
from qopt.seed import seed

URI = os.environ.get("QOPT_TEST_URI", "mongodb://127.0.0.1:27017")
N_ORDERS = int(os.environ.get("QOPT_TEST_ORDERS", "60000"))


@pytest.fixture(scope="session")
def dbs():
    client = MongoClient(URI, serverSelectionTimeoutMS=1500)
    try:
        client.admin.command("ping")
    except Exception:
        pytest.skip(f"no MongoDB reachable at {URI}; integration tests skipped")
    primary, shadow = client["qopt_test_p"], client["qopt_test_s"]
    seed(primary, N_ORDERS)
    clone_db(primary, shadow)
    yield primary, shadow
    client.drop_database("qopt_test_p")
    client.drop_database("qopt_test_s")
