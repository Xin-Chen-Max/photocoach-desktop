"""PhotoCoach-only OS credential storage, without third-party packages.

- Windows: Credential Manager via ``Advapi32`` (``WindowsCredentialStore``).
- macOS: login Keychain via ``/usr/bin/security`` (``MacOSKeychainStore``); the key is
  passed hex-encoded on stdin to ``security -i`` so it never appears in any process argv.

Generic credential blobs are application-defined ASCII bytes, not UTF-16 passwords.
Keys remain Python strings while in use; wiping temporary native buffers is best effort
and cannot erase every copy made by Python, the OS, or an API transport.
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from typing import Callable


CRED_TYPE_GENERIC = 1
CRED_PERSIST_LOCAL_MACHINE = 2
ERROR_NOT_FOUND = 1168
MAX_CREDENTIAL_BLOB_BYTES = 5 * 512
MAX_TARGET_CHARACTERS = 256
_TARGET_PATTERN = re.compile(r"PhotoCoach/[A-Za-z0-9][A-Za-z0-9._:/-]*\Z")

# Fixed-width Win32 types also keep fake-DLL tests correct on non-Windows hosts.
_DWORD = ctypes.c_uint32
_BOOL = ctypes.c_int32
_BYTE = ctypes.c_ubyte
_LPBYTE = ctypes.POINTER(_BYTE)


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", _DWORD), ("dwHighDateTime", _DWORD)]


class _CREDENTIAL_ATTRIBUTEW(ctypes.Structure):
    _fields_ = [("Keyword", ctypes.c_wchar_p), ("Flags", _DWORD),
                ("ValueSize", _DWORD), ("Value", _LPBYTE)]


class _CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", _DWORD), ("Type", _DWORD),
        ("TargetName", ctypes.c_wchar_p), ("Comment", ctypes.c_wchar_p),
        ("LastWritten", _FILETIME), ("CredentialBlobSize", _DWORD),
        ("CredentialBlob", _LPBYTE), ("Persist", _DWORD),
        ("AttributeCount", _DWORD),
        ("Attributes", ctypes.POINTER(_CREDENTIAL_ATTRIBUTEW)),
        ("TargetAlias", ctypes.c_wchar_p), ("UserName", ctypes.c_wchar_p),
    ]


_PCREDENTIALW = ctypes.POINTER(_CREDENTIALW)


class CredentialError(RuntimeError):
    """Fixed user-facing messages never include a key, target, or native error text."""
    def __init__(self, code: str, *, store: str | None = None):
        if store is None:
            from .platform_support import credential_store_name
            store = credential_store_name()[0]
        messages = {
            "unavailable": f"{store} is unavailable. Use a key for this session only.",
            "target": "The saved-key destination is invalid.",
            "key": "Enter a nonempty API key containing printable ASCII characters without spaces.",
            "too_long": f"This API key is too long for {store}. Use it for this session only.",
            "read": f"The saved API key could not be read from {store}.",
            "write": f"The API key could not be saved to {store}.",
            "delete": f"The saved API key could not be deleted from {store}.",
            "invalid": "The saved API key is invalid. Replace or delete the saved key.",
        }
        self.code = code if isinstance(code, str) and code in messages else "unavailable"
        super().__init__(messages[self.code])


class _WinCredAPI:
    def __init__(self, dll, last_error: Callable[[], int]):
        self.CredReadW = dll.CredReadW
        self.CredReadW.argtypes = [ctypes.c_wchar_p, _DWORD, _DWORD,
                                   ctypes.POINTER(_PCREDENTIALW)]
        self.CredReadW.restype = _BOOL
        self.CredWriteW = dll.CredWriteW
        self.CredWriteW.argtypes = [_PCREDENTIALW, _DWORD]
        self.CredWriteW.restype = _BOOL
        self.CredDeleteW = dll.CredDeleteW
        self.CredDeleteW.argtypes = [ctypes.c_wchar_p, _DWORD, _DWORD]
        self.CredDeleteW.restype = _BOOL
        self.CredFree = dll.CredFree
        self.CredFree.argtypes = [ctypes.c_void_p]
        self.CredFree.restype = None
        self.last_error = last_error


def _load_api() -> _WinCredAPI:
    if os.name != "nt":
        raise CredentialError("unavailable")
    try:
        # Load the operating-system DLL from System32, never the working directory.
        dll = ctypes.WinDLL("Advapi32.dll", use_last_error=True, winmode=0x00000800)
        return _WinCredAPI(dll, ctypes.get_last_error)
    except Exception:
        raise CredentialError("unavailable") from None


def _validate_target(target: str) -> None:
    if (not isinstance(target, str) or len(target) > MAX_TARGET_CHARACTERS or
            _TARGET_PATTERN.fullmatch(target) is None):
        raise CredentialError("target")


def _validate_key(key: str) -> None:
    # Same character/length constraints as ApiCoach, followed by WinCred's byte cap.
    if (not isinstance(key, str) or not key or len(key) > 4096 or
            any(ord(character) < 33 or ord(character) > 126 for character in key)):
        raise CredentialError("key")
    if len(key) > MAX_CREDENTIAL_BLOB_BYTES:
        raise CredentialError("too_long")


def _wipe(pointer, size: int) -> None:
    """Best-effort cleanup of a known, bounded buffer; never masks the main result."""
    if pointer and 0 < size <= MAX_CREDENTIAL_BLOB_BYTES:
        try:
            ctypes.memset(pointer, 0, size)
        except Exception:
            pass


class WindowsCredentialStore:
    """Exact-target generic credentials for this Windows account and computer only.

    Construction does not access Windows. Read, write, and delete initialize the
    native API lazily. No credentials are enumerated and no keys are cached here.
    ``_loader`` is an offline-test injection point, never read from saved settings.
    """
    def __init__(self, *, _loader: Callable | None = None):
        self._loader = _loader
        self._api = None

    def _get_api(self):
        if self._api is None:
            try:
                self._api = (self._loader or _load_api)()
            except Exception:
                raise CredentialError("unavailable") from None
        return self._api

    def read(self, target: str) -> str | None:
        _validate_target(target)
        api = self._get_api()
        result = _PCREDENTIALW()
        blob = None
        blob_size = 0
        copy = None
        try:
            if not api.CredReadW(target, CRED_TYPE_GENERIC, 0, ctypes.byref(result)):
                if api.last_error() == ERROR_NOT_FOUND:
                    return None
                raise CredentialError("read")
            if not result:
                raise CredentialError("invalid")
            credential = result.contents
            blob = credential.CredentialBlob
            blob_size = int(credential.CredentialBlobSize)
            if (credential.Type != CRED_TYPE_GENERIC or not blob or
                    not 0 < blob_size <= MAX_CREDENTIAL_BLOB_BYTES):
                raise CredentialError("invalid")
            copy = (_BYTE * blob_size)()
            ctypes.memmove(copy, blob, blob_size)
            if any(value < 33 or value > 126 for value in copy):
                raise CredentialError("invalid")
            return bytes(copy).decode("ascii")
        except CredentialError:
            raise
        except Exception:
            raise CredentialError("read") from None
        finally:
            _wipe(copy, blob_size)
            _wipe(blob, blob_size)
            if result:
                try:
                    api.CredFree(result)
                except Exception:
                    pass

    def write(self, target: str, key: str) -> None:
        _validate_target(target)
        _validate_key(key)
        api = self._get_api()
        blob = (_BYTE * len(key))(*(ord(character) for character in key))
        try:
            credential = _CREDENTIALW()
            credential.Type = CRED_TYPE_GENERIC
            credential.TargetName = target
            credential.CredentialBlobSize = len(key)
            credential.CredentialBlob = ctypes.cast(blob, _LPBYTE)
            credential.Persist = CRED_PERSIST_LOCAL_MACHINE
            credential.UserName = "PhotoCoach"
            if not api.CredWriteW(ctypes.byref(credential), 0):
                raise CredentialError("write")
        except CredentialError:
            raise
        except Exception:
            raise CredentialError("write") from None
        finally:
            _wipe(blob, len(key))

    def delete(self, target: str) -> None:
        _validate_target(target)
        api = self._get_api()
        try:
            if not api.CredDeleteW(target, CRED_TYPE_GENERIC, 0):
                if api.last_error() == ERROR_NOT_FOUND:
                    return
                raise CredentialError("delete")
        except CredentialError:
            raise
        except Exception:
            raise CredentialError("delete") from None



# ---------------------------------------------------------------------------
# macOS Keychain
# ---------------------------------------------------------------------------

SECURITY_BINARY = "/usr/bin/security"
KEYCHAIN_ACCOUNT = "PhotoCoach"
KEYCHAIN_STORE_NAME = "macOS Keychain"
SEC_ITEM_NOT_FOUND_EXIT = 44  # errSecItemNotFound as reported by security(1)
_KEYCHAIN_TIMEOUT_SECONDS = 30  # a locked keychain may show an unlock prompt


class _SecurityCLI:
    """Runs fixed ``security`` subcommands; never uses a shell or puts a key in argv."""

    def __init__(self, binary: str = SECURITY_BINARY, runner: Callable | None = None):
        self.binary = binary
        self.runner = runner or subprocess.run

    def run(self, args: list[str], stdin: bytes | None = None) -> tuple[int, bytes]:
        proc = self.runner(
            [self.binary, *args],
            input=stdin if stdin is not None else b"",
            capture_output=True,
            timeout=_KEYCHAIN_TIMEOUT_SECONDS,
            check=False,
        )
        return int(proc.returncode), bytes(proc.stdout or b"")


def _load_keychain_api() -> _SecurityCLI:
    if sys.platform != "darwin" or not os.path.isfile(SECURITY_BINARY):
        raise CredentialError("unavailable", store=KEYCHAIN_STORE_NAME)
    return _SecurityCLI()


class MacOSKeychainStore:
    """Exact-target generic passwords in the user's login Keychain (service = target).

    Same contract and error codes as ``WindowsCredentialStore``: construction does not
    touch the Keychain; ``read`` returns ``None`` when nothing is saved; ``delete`` of a
    missing item succeeds. Writes pass the key hex-encoded (``-X``) on stdin to
    ``security -i`` so it is absent from every process argument list, then read the item
    back to confirm it was stored. ``_loader`` is an offline-test injection point.
    """

    def __init__(self, *, _loader: Callable | None = None):
        self._loader = _loader
        self._api = None

    def _error(self, code: str) -> CredentialError:
        return CredentialError(code, store=KEYCHAIN_STORE_NAME)

    def _get_api(self):
        if self._api is None:
            try:
                self._api = (self._loader or _load_keychain_api)()
            except Exception:
                raise self._error("unavailable") from None
        return self._api

    def _validate(self, target: str, key=...) -> None:
        try:
            _validate_target(target)
            if key is not ...:
                _validate_key(key)
        except CredentialError as error:
            raise self._error(error.code) from None

    def read(self, target: str) -> str | None:
        self._validate(target)
        api = self._get_api()
        try:
            code, out = api.run(["find-generic-password", "-a", KEYCHAIN_ACCOUNT, "-s", target, "-w"])
        except Exception:
            raise self._error("read") from None
        if code == SEC_ITEM_NOT_FOUND_EXIT:
            return None
        if code != 0:
            raise self._error("read")
        data = bytearray(out)
        try:
            while data and data[-1] in (0x0A, 0x0D):
                data.pop()
            if (not 0 < len(data) <= MAX_CREDENTIAL_BLOB_BYTES or
                    any(value < 33 or value > 126 for value in data)):
                raise self._error("invalid")
            return bytes(data).decode("ascii")
        finally:
            for index in range(len(data)):
                data[index] = 0

    def write(self, target: str, key: str) -> None:
        self._validate(target, key)
        api = self._get_api()
        # Target matches [A-Za-z0-9._:/-] and the payload is hex, so no quoting is needed.
        command = bytearray(
            f"add-generic-password -U -a {KEYCHAIN_ACCOUNT} -s {target} -l {target} -X ".encode("ascii"))
        command += key.encode("ascii").hex().encode("ascii") + b"\n"
        try:
            code, _ = api.run(["-i"], stdin=bytes(command))
        except Exception:
            raise self._error("write") from None
        finally:
            for index in range(len(command)):
                command[index] = 0
        if code != 0:
            raise self._error("write")
        try:
            stored = self.read(target)
        except CredentialError:
            raise self._error("write") from None
        if stored != key:
            raise self._error("write")

    def delete(self, target: str) -> None:
        self._validate(target)
        api = self._get_api()
        try:
            code, _ = api.run(["delete-generic-password", "-a", KEYCHAIN_ACCOUNT, "-s", target])
        except Exception:
            raise self._error("delete") from None
        if code not in (0, SEC_ITEM_NOT_FOUND_EXIT):
            raise self._error("delete")


def default_credential_store(*, platform: str | None = None):
    """Keychain on macOS; Windows Credential Manager elsewhere (reports ``unavailable`` off Windows)."""
    from .platform_support import is_macos

    return MacOSKeychainStore() if is_macos(platform) else WindowsCredentialStore()
