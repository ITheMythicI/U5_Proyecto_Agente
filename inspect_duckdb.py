
import duckdb

DB_PATH = "data/lakehouse/epl.duckdb"

con = duckdb.connect(DB_PATH, read_only=True)

print("\n" + "=" * 65)
print("AUDITORÍA DE DUCKDB")
print("=" * 65)

tables = con.execute("SHOW TABLES").fetchall()

print(f"\nTablas encontradas: {len(tables)}")

for (table,) in tables:
    print("\n" + "-" * 65)
    print(f"TABLA: {table}")

    schema = con.execute(
        f'DESCRIBE "{table}"'
    ).fetchall()

    for column in schema:
        print(f"  {column[0]:30} {column[1]}")

    count = con.execute(
        f'SELECT COUNT(*) FROM "{table}"'
    ).fetchone()[0]

    print(f"\n  Registros: {count:,}")

    # Muestra una pequeña muestra de datos
    sample = con.execute(
        f'SELECT * FROM "{table}" LIMIT 2'
    ).fetchdf()

    print("\n  Muestra:")
    print(sample.to_string(index=False))

print("\n" + "=" * 65)
print("AUDITORÍA FINALIZADA")
print("=" * 65)

con.close()
