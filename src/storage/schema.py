DATABASE_SCHEMA_VERSION = "1.0"

TELEMETRY_TABLE = """
CREATE TABLE IF NOT EXISTS telemetry (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    timestamp TEXT NOT NULL,

    hostname TEXT NOT NULL,

    operating_system TEXT NOT NULL,


    cpu TEXT,

    memory TEXT,

    disk TEXT,

    network TEXT,

    hardware TEXT,


    collector_version TEXT,

    created_at TEXT DEFAULT CURRENT_TIMESTAMP

);
"""


INDEXES = [

    """
    CREATE INDEX IF NOT EXISTS idx_timestamp
    ON telemetry(timestamp);
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_hostname
    ON telemetry(hostname);
    """

]
