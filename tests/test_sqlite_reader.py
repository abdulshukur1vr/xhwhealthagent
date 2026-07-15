from storage.sqlite_reader import SQLiteReader


reader = SQLiteReader(
    "data/telemetry.db"
)


records = reader.latest(
    10
)


print(
    "Records:",
    len(records)
)


for r in records:

    print(
        r.summary()
    )

    print(
        r.cpu
    )

    print(
        r.memory
    )
