#!/usr/bin/env bash
# Checks sql/schema.sql against a real PostgreSQL server.
#
#   ./sql/verify_schema.sh "postgresql://user:password@localhost:5432/student_predictor"
#
# Safe to run on a real database: everything happens in a temporary schema that is
# dropped at the end, so your prediction_logs table and its rows are never touched.
# Requires the `psql` client.
set -u
URL="${1:-${DATABASE_URL:-}}"
if [ -z "$URL" ]; then
  echo "usage: $0 <postgresql-connection-url>   (or set DATABASE_URL)" >&2
  exit 2
fi
URL="${URL/postgresql+psycopg2:\/\//postgresql://}" # psql does not understand the SQLAlchemy driver suffix
HERE="$(cd "$(dirname "$0")" && pwd)"
SCHEMA="schema_check_$$"
failures=0

run() { psql "$URL" -X -q -v ON_ERROR_STOP=0 -tA "$@" 2>&1; }
ok()   { echo "  ok    $1"; }
fail() { echo "  FAIL  $1"; failures=$((failures + 1)); }

trap 'run -c "DROP SCHEMA IF EXISTS $SCHEMA CASCADE" >/dev/null' EXIT

run -c "CREATE SCHEMA $SCHEMA" >/dev/null || { echo "cannot create a temporary schema" >&2; exit 2; }
SP="SET search_path TO $SCHEMA;"

echo "Verifying schema.sql in temporary schema $SCHEMA"
out=$(psql "$URL" -X -q -v ON_ERROR_STOP=1 -c "$SP" -f "$HERE/schema.sql" 2>&1) && ok "schema.sql applies" || { echo "$out"; fail "schema.sql applies"; }
out=$(psql "$URL" -X -q -v ON_ERROR_STOP=1 -c "$SP" -f "$HERE/schema.sql" 2>&1 | grep -iv "skipping") && fail "second run should be a no-op: $out" || ok "schema.sql is idempotent (second run is harmless)"

INS="INSERT INTO prediction_logs (study_hours, attendance, quiz_marks, predicted_class)"

cols=$(run -c "$SP SELECT string_agg(column_name, ',' ORDER BY ordinal_position) FROM information_schema.columns WHERE table_schema='$SCHEMA' AND table_name='prediction_logs'" | tail -1)
[ "$cols" = "id,study_hours,attendance,quiz_marks,predicted_class,created_at" ] && ok "columns are exactly: $cols" || fail "unexpected columns: $cols"

res=$(run -c "$SP $INS VALUES (6.5, 92, 81, 'Excellent') RETURNING created_at IS NOT NULL" | tail -1)
[ "$res" = "t" ] && ok "valid row accepted, created_at defaults to now()" || fail "valid insert: $res"

res=$(run -c "$SP $INS VALUES (0,0,0,'At-Risk'),(24,100,100,'Excellent')" | tail -1)
case "$res" in *ERROR*) fail "boundary values rejected: $res";; *) ok "inclusive boundary values accepted (0 and 24/100/100)";; esac

for values in "25,50,50" "-1,50,50" "5,150,50" "5,-0.1,50" "5,50,101" "5,50,-5" \
              "'NaN',50,50" "5,'NaN',50" "5,50,'NaN'" "'Infinity',50,50" "5,'-Infinity',50"; do
  # Match the WHOLE error text: psql prints "ERROR: ... violates check constraint" on one
  # line and a "DETAIL: Failing row ..." line after it.
  res=$(run -c "$SP $INS VALUES ($values,'X')")
  case "$res" in *"violates check constraint"*) ok "rejected ($values)";; *) fail "($values) was NOT rejected: ${res:-the insert was accepted}";; esac
done

res=$(run -c "$SP $INS VALUES (1,1,1,NULL)")
case "$res" in *"not-null constraint"*) ok "NULL predicted_class rejected";; *) fail "NULL accepted: ${res:-the insert was accepted}";; esac

count=$(run -c "$SP SELECT count(*) FROM prediction_logs" | tail -1)
[ "$count" = "3" ] && ok "exactly the 3 valid rows were stored" || fail "expected 3 rows, found $count"

echo
if [ "$failures" -eq 0 ]; then echo "All schema checks passed."; else echo "$failures check(s) FAILED."; fi
exit "$failures"
