TELEMETRY_TABLE = """
CREATE TABLE IF NOT EXISTS telemetry (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    timestamp TEXT NOT NULL,

    hostname TEXT NOT NULL,

    operating_system TEXT NOT NULL,


    cpu_json TEXT,

    memory_json TEXT,

    disk_json TEXT,

    network_json TEXT,

    hardware_json TEXT,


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
