-- Resolve the recoverable copy without replacing the historical run input path.
SELECT alias_id,
       legacy_path_alias,
       hardlink_peer_path,
       archive_host,
       archive_uri,
       archive_relative_path,
       byte_size,
       sha256,
       alias_relation,
       source_path_status
FROM legacy_path_alias
WHERE alias_id = 'MB-R1-MD-SHARED-INITIAL-STRUCTURE-20261201';

-- Find the recovery URI by content identity.
SELECT archive_host, archive_uri, archive_relative_path, byte_size, sha256
FROM legacy_path_alias
WHERE sha256 = 'e2f72e149940af7fd9016d2e1d58545cbe4734f935d91d9e4dc84c2e7645e454';
