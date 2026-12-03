from __future__ import annotations

import os
from dataclasses import dataclass

from pymongo import MongoClient
from pymongo.database import Database
from pymongo.uri_parser import parse_uri


class ConfigError(Exception):
    pass


def _nodes(uri: str) -> frozenset:
    return frozenset(parse_uri(uri)["nodelist"])


@dataclass(frozen=True)
class Settings:
    primary_uri: str = "mongodb://localhost:27017"
    primary_db: str = "qopt_demo"
    shadow_uri: str = "mongodb://localhost:27018"
    shadow_db: str = "qopt_demo"
    model: str = "claude-sonnet-5-5"

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        return cls(
            primary_uri=os.environ.get("QOPT_PRIMARY_URI", d.primary_uri),
            primary_db=os.environ.get("QOPT_PRIMARY_DB", d.primary_db),
            shadow_uri=os.environ.get("QOPT_SHADOW_URI", d.shadow_uri),
            shadow_db=os.environ.get("QOPT_SHADOW_DB", d.shadow_db),
            model=os.environ.get("QOPT_MODEL", d.model),
        )

    def check(self) -> None:
        """Refuse to run when shadow and primary are the same database."""
        same_server = _nodes(self.primary_uri) & _nodes(self.shadow_uri)
        if same_server and self.primary_db == self.shadow_db:
            raise ConfigError(
                "shadow and primary resolve to the same server and database name. "
                "Experiments create and drop indexes, so they must never run on the primary."
            )

    def connect(self) -> tuple[Database, Database]:
        self.check()
        primary = MongoClient(self.primary_uri, appname="qopt-primary")[self.primary_db]
        shadow = MongoClient(self.shadow_uri, appname="qopt-shadow")[self.shadow_db]
        return primary, shadow
