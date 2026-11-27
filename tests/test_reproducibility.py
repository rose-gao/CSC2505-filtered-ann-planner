
import hashlib

from src.reproducibility import sha256_file


def test_sha256_file(tmp_path):
    path = tmp_path / "test.txt"

    content = b"filtered ANN search"
    path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert sha256_file(path) == expected


def test_checksum_changes(tmp_path):
    path = tmp_path / "test.txt"

    path.write_bytes(b"original")
    checksum_a = sha256_file(path)

    path.write_bytes(b"modified")
    checksum_b = sha256_file(path)

    assert checksum_a != checksum_b
