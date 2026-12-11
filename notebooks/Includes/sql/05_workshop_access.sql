-- BancoBricks · workshop co-instructor / participant access (HUMANS, not agents).
-- Placeholders: {catalog}, {principal} (a user e-mail or a group name). Re-applied on every setup run.
-- Co-instructors get full control of the workshop catalog (they can re-run setup, deploy and reset the demo).
GRANT ALL PRIVILEGES ON CATALOG {catalog} TO `{principal}`
-- @@
GRANT MANAGE ON CATALOG {catalog} TO `{principal}`
