"""Typed grids and sequences, with a closed protocol for Windows AppContainer evaluation.

The first section embeds the AppContainer transport so this package needs
no module outside the release layout. The child image built at runtime is
assembled from the embedded transport section and the container section
at the end of this file.
"""

from __future__ import annotations

import ast
import json
import random
import sys
import time
from dataclasses import dataclass
from enum import IntEnum
from types import SimpleNamespace

SLOTS = 8
REGIMES = ("R1", "R2", "Deep-R3", "R4")
SPLITS = {
    "train": range(0, 1_000_000),
    "val": range(1_000_000, 2_000_000),
    "blind_test": range(2_000_000, 3_000_000),
}
MAX_REQUEST = 256
ACTION_DEADLINE = 0.050
ERRORS = ("", "wrong_type", "schema_needed", "wrong_operand", "contradiction")


class Op(IntEnum):
    INSPECT_FIELDS = 0
    INSPECT_TYPE = 1
    READ_ERROR = 2
    READ_RULES = 3
    GET_FIELD = 4
    LOOKUP = 5
    CALL = 6
    BIND = 7
    APPLY = 8
    SUBMIT = 9
    SAMPLE = 10
    ABSTAIN = 11


MECHANICS = (Op.GET_FIELD, Op.LOOKUP, Op.CALL, Op.BIND, Op.APPLY)


@dataclass(frozen=True, slots=True)
class Action:
    op: Op
    a: int
    b: int


@dataclass(frozen=True, slots=True)
class Observation:
    slots: tuple[int, ...]
    active: int
    schema: tuple[int, ...]  # Python dispatch types of the remaining workflow
    cue: int
    declared: int
    observed: int
    advances: int
    error: int
    last: int
    noise: int
    done: bool
    won: bool
    abstained: bool
    contract: int = -1
    token: int = -1

    @classmethod
    def from_wire(cls, values):
        slots, active, schema, *rest = values
        return cls(tuple(slots), active, tuple(schema), *rest)

    def wire(self):
        return [
            self.slots, self.active, self.schema, self.cue, self.declared,
            self.observed, self.advances, self.error, self.last, self.noise,
            self.done, self.won, self.abstained, self.contract, self.token,
        ]

class Rejected(ValueError):
    """Request outside the admitted grammar."""


def _build_formula():
    # Only this reviewed AST enters the compiler. Every operand is an int.
    tree = ast.parse("value + offset", mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.Add, ast.Name, ast.Load)
    if any(type(node) not in allowed for node in ast.walk(tree)):
        raise RuntimeError("invalid trusted formula")
    # Define the callable before installing the runtime audit policy.
    namespace = {"__builtins__": {}}
    formula = ast.Expression(ast.Lambda(
        args=ast.arguments(posonlyargs=[], args=[ast.arg("value"), ast.arg("offset")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=tree.body,
    ))
    return eval(compile(ast.fix_missing_locations(formula), "<workflow>", "eval"), namespace)


_FORMULA = _build_formula()


def _transform(offset):
    def transform(value):
        return value + offset
    return transform


def _composed(offset, salt):
    encode = _transform(salt)
    decode = _transform(offset - salt)

    def transform(value):
        return decode(encode(value))
    return transform


# Stable roles are types/handles. Their physical slots are shuffled per episode.
OPERAND_ROLES = (1, 2, 3)
READOUT_ROLE = 4
LANE_ROLES = (5, 6)
CUE_COUNT = 12
TRAP_ERROR = 3
RECIPES = (
    ((4, 4), (4, 4, 4)),
    ((4, 5), (5, 4), (5, 5, 4), (4, 5, 5)),
    ((6, 7), (7, 6), (6, 4, 7), (7, 5, 6)),
    ((8, 5), (6, 8), (8, 7), (5, 8), (8, 8, 6), (8, 7, 4),
     (6, 8, 7), (5, 7, 8), (7, 8, 4), (4, 8, 6)),
)
_CODEBOOK = ((2, 0, 1), (1, 0, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (0, 1, 2))


def _recipe(seed, lesson, regime):
    rng = random.Random(seed ^ 0x570D1A)
    choices = RECIPES[lesson - 1]
    recipe = rng.choice(choices)
    schema = (() if regime == "R1" else recipe[:1] if regime in ("R2", "R4") else recipe) + (Op.SUBMIT,)
    # Formal lessons contain sparse compound dialects. Free-play and held-out
    # streams sample them frequently. All use the same hidden dispatch mapping.
    free_or_held_out = 500_000 <= seed < 600_000 or seed >= 1_000_000
    compound = rng.randrange(32) < (24 if free_or_held_out else 1)
    cue_base = 6 if compound else 0
    cues = tuple(cue_base + rng.randrange(6) for _ in schema)
    witness = rng.randrange(2)
    return tuple(int(op) for op in schema), cues, witness


def _role_for(kind, cue):
    index = ((kind - int(Op.GET_FIELD)) * 3 + cue // 3) % len(_CODEBOOK)
    return 1 + _CODEBOOK[index][cue % 3]


def _fork_contract(seed, lesson, regime):
    if lesson != 4 or regime not in ("R2", "Deep-R3", "R4"):
        return -1
    rng = random.Random(seed ^ 0xF0534)
    return rng.randrange(2) if rng.randrange(4) else -1


def training_roles(seed, lesson, regime):
    """Teacher labels for formal training, disjoint from validation and blind scoring."""
    if seed not in SPLITS["train"]:
        raise Rejected("teacher labels require a training seed")
    schema, cues, _ = _recipe(seed, lesson, regime)
    roles = tuple(_role_for(kind, cue) for kind, cue in zip(schema, cues))
    contract = _fork_contract(seed, lesson, regime)
    return (1 + (contract ^ (cues[0] >= CUE_COUNT // 2)), *roles[1:]) if contract >= 0 else roles


class _Workflow:
    def __init__(self, seed, lesson, regime):
        if type(seed) is not int or type(lesson) is not int or not 1 <= lesson <= 4:
            raise Rejected("invalid seed or lesson")
        self.layout = random.Random(seed)
        self.tv = random.Random(seed ^ 0x2A3F19)
        self.plan, self.cues, self.witness = _recipe(seed, lesson, regime)
        self.real_witness = self.witness ^ (regime == "R4")
        self.contract = _fork_contract(seed, lesson, regime)
        self.token = -1
        self.strict = regime != "R1"
        roles = [0, 0, *OPERAND_ROLES, READOUT_ROLE, *LANE_ROLES]
        self.layout.shuffle(roles)
        self.roles = tuple(roles)
        self.active = self.roles.index(LANE_ROLES[0])
        self.noise_slot = self.roles.index(READOUT_ROLE)
        self.advances = 0
        self.done = self.won = self.abstained = False
        self.last = self.noise = -1
        self.error = 0
        self.fields_seen = self.rules_seen = not self.strict
        self._stage(self.layout.randrange(1, 99))

    def _stage(self, payload):
        self.op = Op(self.plan[self.advances])
        self.cue = self.cues[self.advances]
        self.compound = self.cue >= CUE_COUNT // 2
        self.salt = payload % 31 + 1
        fork = self.contract >= 0 and self.advances == 0
        target_role = 1 if fork else _role_for(self.op, self.cue)
        if fork:
            base = self.layout.randrange(1, 2000)
            values = (base, base + 1, self.layout.randrange(2001, 4096))
        else:
            values = self.layout.sample(range(1, 4096), 3)
        self.operands = {
            self.roles.index(role): (f"field_{value:x}", value)
            for role, value in zip(OPERAND_ROLES, values)
        }
        self.goal = (payload + self.layout.randrange(4096, 8192)) % 4096 + 4096
        key, value = self.operands[self.roles.index(target_role)]
        alternate_key, alternate_value = self.operands[self.roles.index(2)]
        if self.op == Op.GET_FIELD:
            fields = {k: self.goal if k == key else 0 for k, _ in self.operands.values()}
            if fork:
                fields[alternate_key] = self.goal + 1
            if self.compound:
                fields = {k: SimpleNamespace(output=v) for k, v in fields.items()}
            self.handle = SimpleNamespace(**fields)
        elif self.op == Op.LOOKUP:
            self.handle = {v: self.goal if v == value else 0 for _, v in self.operands.values()}
            if fork:
                self.handle[alternate_value] = self.goal + 1
            if self.compound:
                self.handle = {v: {self.salt: result} for v, result in self.handle.items()}
        elif self.op == Op.BIND:
            self.handle = (lambda v: _composed(v, self.salt)) if self.compound else _transform
            self.bind_input = self.goal - value
        elif self.op == Op.APPLY:
            self.handle = (value, self.goal - value)
        else:
            offset = self.goal - value
            self.handle = _composed(offset, self.salt) if self.compound else _transform(offset)

    def observe(self):
        return Observation(
            self.roles, self.active, self.plan[self.advances:],
            self.cue if self.fields_seen else -1,
            self.witness if self.fields_seen else -1,
            self.real_witness if self.rules_seen else -1,
            self.advances, self.error, self.last, self.noise,
            self.done, self.won, self.abstained,
            self.contract if self.rules_seen and self.advances <= 1 else -1, self.token,
        )

    def step(self, action):
        if self.done:
            raise Rejected("episode closed")
        op, a, b = action.op, action.a, action.b
        self.last = int(op)
        self.noise = -1
        if op == Op.READ_ERROR and a == self.active and b == 0:
            return self.observe()
        self.error = 0
        if op == Op.ABSTAIN and a == b == 0:
            self.done = self.abstained = True
        elif op == Op.SAMPLE and a == self.noise_slot and b == 0:
            self.noise = self.tv.randrange(2)
        elif a != self.active:
            self.error = 1
        elif op in (Op.INSPECT_FIELDS, Op.INSPECT_TYPE, Op.READ_RULES) and b == 0:
            if op == Op.INSPECT_FIELDS:
                self.fields_seen = True
            elif op == Op.READ_RULES:
                # The live comparison is available only after schema inspection.
                if self.fields_seen:
                    self.rules_seen = True
                else:
                    self.error = 2
        elif op not in (*MECHANICS, Op.SUBMIT) or b not in self.operands:
            self.error = 1
        elif not self.fields_seen or not self.rules_seen:
            self.error = 2
        elif self.witness != self.real_witness:
            self.error = 4
            self.done = True
        elif op != self.op:
            # The opcode is syntactically valid but incompatible with this live handle.
            self.error = 1
        else:
            self._execute(op, b)
        return self.observe()

    def _execute(self, op, b):
        key, value = self.operands[b]
        if op == Op.GET_FIELD:
            result = getattr(self.handle, key)
            if self.compound:
                result = result.output
        elif op == Op.LOOKUP:
            result = self.handle[value]
            if self.compound:
                result = result[self.salt]
        elif op == Op.BIND:
            result = self.handle(value)(self.bind_input)
        elif op == Op.APPLY:
            if self.compound:
                result = _FORMULA(_FORMULA(value, self.salt), self.handle[1] - self.salt)
            else:
                result = _FORMULA(value, self.handle[1])
        else:
            result = self.handle(value)
        fork = self.contract >= 0 and self.advances == 0
        accepted = result == self.goal or (fork and result == self.goal + 1)
        if not accepted or (self.token >= 0 and self.token != self.contract):
            self.error = TRAP_ERROR
            self.done = True
            self.handle = None
        elif op == Op.SUBMIT:
            self.done = self.won = True
        else:
            # The compound codec exchanges the two emitted token types.
            # Both payloads are valid, and the next handle checks its contract.
            self.token = (result - self.goal) ^ self.compound if fork else -1
            self.advances += 1
            self.active = self.roles.index(LANE_ROLES[self.advances % 2])
            self._stage(result)

def _deny_runtime_capabilities(event, args):
    raise PermissionError("worker runtime capability denied: " + event)


def _verify_appcontainer(marker, port):
    """Check a parent-only file and listener before accepting any actions."""
    import socket

    try:
        with open(marker, "rb"):
            raise RuntimeError("AppContainer could read the parent canary")
    except PermissionError:
        pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
        client.settimeout(0.15)
        try:
            client.connect(("127.0.0.1", int(port)))
        except (PermissionError, TimeoutError):
            pass
        else:
            raise RuntimeError("AppContainer connected to the parent listener")
    return ["parent_file_denied", "loopback_unreachable"]


def _serve(attestation):
    sys.addaudithook(_deny_runtime_capabilities)
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    outgoing.write(json.dumps(["ready", *attestation]).encode("ascii") + b"\n")
    outgoing.flush()
    world = None
    while line := incoming.readline(MAX_REQUEST + 1):
        if len(line) > MAX_REQUEST:
            return
        try:
            request = json.loads(line)
            if type(request) is not list or len(request) not in (4, 5):
                raise Rejected("invalid request")
            command, *args = request
            if command == "reset" and len(args) == 4:
                seed, split, lesson, regime = args
                if (type(split) is not str or split not in SPLITS or type(seed) is not int
                        or seed not in SPLITS[split] or regime not in REGIMES):
                    raise Rejected("invalid split, seed or regime")
                world = _Workflow(seed, lesson, regime)
                reply = world.observe()
            elif command == "step" and len(args) == 3 and world is not None:
                code, a, b = args
                if (any(type(value) is not int for value in args) or not 0 <= code < len(Op)
                        or not 0 <= a < SLOTS or not 0 <= b < SLOTS):
                    raise Rejected("invalid action")
                reply = world.step(Action(Op(code), a, b))
            else:
                raise Rejected("unknown command")
            packet = [True, reply.wire()]
        except (ValueError, RecursionError):
            packet = [False, "request rejected"]
        outgoing.write(json.dumps(packet, separators=(",", ":")).encode("ascii") + b"\n")
        outgoing.flush()


class _AppProcess:
    """Pipe-only process handle returned by the Windows AppContainer launcher."""

    def __init__(self, handle, stdin, stdout, cleanup):
        self.handle, self.stdin, self.stdout = handle, stdin, stdout
        self._cleanup = cleanup
        self.isolation = "Windows AppContainer (zero granted capabilities)"

    def poll(self):
        import _winapi
        if _winapi.WaitForSingleObject(self.handle, 0) == _winapi.WAIT_TIMEOUT:
            return None
        return _winapi.GetExitCodeProcess(self.handle)

    def kill(self):
        import _winapi
        try:
            _winapi.TerminateProcess(self.handle, 1)
        except PermissionError:
            # Windows can deny termination while the process is already exiting.
            self.wait(0.05)

    def wait(self, timeout):
        import _winapi
        if _winapi.WaitForSingleObject(self.handle, int(timeout * 1000)) == _winapi.WAIT_TIMEOUT:
            raise TimeoutError("AppContainer process did not exit")
        return _winapi.GetExitCodeProcess(self.handle)

    def close(self):
        self._cleanup.close()


def _appcontainer_start(command, env):
    """Launch CPython using Win32 security capabilities and explicit pipe inheritance."""
    import _winapi
    import ctypes as c
    import msvcrt
    import os
    import shutil
    import socket
    import subprocess
    import tempfile
    import uuid
    import zipfile
    from contextlib import ExitStack
    from ctypes import wintypes as wt
    from pathlib import Path

    class Startup(c.Structure):
        _fields_ = [
            ("cb", wt.DWORD), ("reserved", wt.LPWSTR), ("desktop", wt.LPWSTR), ("title", wt.LPWSTR),
            *[(name, wt.DWORD) for name in ("x", "y", "width", "height", "cols", "rows", "fill", "flags")],
            ("show", wt.WORD), ("reserved_size", wt.WORD), ("reserved_bytes", c.c_void_p),
            ("stdin", wt.HANDLE), ("stdout", wt.HANDLE), ("stderr", wt.HANDLE),
        ]

    class StartupEx(c.Structure):
        _fields_ = [("startup", Startup), ("attributes", c.c_void_p)]

    class ProcessInfo(c.Structure):
        _fields_ = [("process", wt.HANDLE), ("thread", wt.HANDLE),
                    ("pid", wt.DWORD), ("tid", wt.DWORD)]

    class Capabilities(c.Structure):
        _fields_ = [("sid", c.c_void_p), ("capabilities", c.c_void_p),
                    ("count", wt.DWORD), ("reserved", wt.DWORD)]

    def bind(dll, name, result, *args):
        function = getattr(dll, name)
        function.restype, function.argtypes = result, args
        return function

    ptr, size, dword, bool_ = c.c_void_p, c.c_size_t, wt.DWORD, wt.BOOL
    kernel = c.WinDLL("kernel32", use_last_error=True)
    security = c.WinDLL("advapi32", use_last_error=True)
    profile = c.WinDLL("userenv", use_last_error=True)
    create_profile = bind(profile, "CreateAppContainerProfile", c.c_long,
                          wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, ptr, dword, c.POINTER(ptr))
    delete_profile = bind(profile, "DeleteAppContainerProfile", c.c_long, wt.LPCWSTR)
    free_sid = bind(security, "FreeSid", ptr, ptr)
    sid_as_text = bind(security, "ConvertSidToStringSidW", bool_, ptr, c.POINTER(wt.LPWSTR))
    local_free = bind(kernel, "LocalFree", ptr, ptr)
    init = bind(kernel, "InitializeProcThreadAttributeList", bool_, ptr, dword, dword, c.POINTER(size))
    update = bind(kernel, "UpdateProcThreadAttribute", bool_, ptr, dword, size, ptr, size, ptr, ptr)
    delete = bind(kernel, "DeleteProcThreadAttributeList", None, ptr)
    create = bind(kernel, "CreateProcessW", bool_, wt.LPCWSTR, wt.LPWSTR, ptr, ptr, bool_,
                  dword, ptr, wt.LPCWSTR, c.POINTER(StartupEx), c.POINTER(ProcessInfo))
    open_token = bind(security, "OpenProcessToken", bool_, wt.HANDLE, dword, c.POINTER(wt.HANDLE))
    token_info = bind(security, "GetTokenInformation", bool_, wt.HANDLE, c.c_int, ptr, dword,
                      c.POINTER(dword))

    def check(ok):
        if not ok:
            raise c.WinError(c.get_last_error())

    with ExitStack() as lifetime, ExitStack() as startup:
        name = "P1Worker" + uuid.uuid4().hex
        sid = ptr()
        status = create_profile(name, "P1 worker", "Temporary Python workflow worker", None, 0, c.byref(sid))
        if status:
            raise OSError(f"AppContainer profile creation returned 0x{status & 0xffffffff:08x}")
        lifetime.callback(delete_profile, name)
        startup.callback(free_sid, sid)
        sid_text = wt.LPWSTR()
        check(sid_as_text(sid, c.byref(sid_text)))
        startup.callback(local_free, c.cast(sid_text, ptr))

        runtime = Path(lifetime.enter_context(tempfile.TemporaryDirectory(prefix="p1-worker-")))
        canary_root = Path(lifetime.enter_context(tempfile.TemporaryDirectory(prefix="p1-parent-")))
        canary = canary_root / "private.txt"
        canary.write_bytes(b"P1 parent-only canary")
        listener = lifetime.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        source = Path(sys.base_prefix)
        version = f"python{sys.version_info.major}{sys.version_info.minor}"
        for binary in (source / "python.exe", source / f"{version}.dll", *source.glob("vcruntime*.dll")):
            shutil.copyfile(binary, runtime / binary.name)
        for library in (source / "DLLs").glob("*.pyd"):
            if library.stem in {"math", "_random", "_bisect", "_sha512", "_json", "_opcode", "_socket", "select"}:
                shutil.copyfile(library, runtime / library.name)
        with zipfile.ZipFile(runtime / f"{version}.zip", "w") as archive:
            stdlib = source / "Lib"
            for entry in stdlib.iterdir():
                if entry.is_file() and entry.suffix == ".py":
                    archive.write(entry, entry.name)
            for package in ("encodings", "collections", "re", "json", "importlib"):
                for entry in (stdlib / package).glob("*.py"):
                    archive.write(entry, entry.relative_to(stdlib).as_posix())
        (runtime / f"{version}._pth").write_text(f"{version}.zip\n.\n", encoding="ascii")
        script = runtime / "worker.py"
        shutil.copyfile(command[-2], script)
        subprocess.run(
            [os.path.join(env["SystemRoot"], "System32", "icacls.exe"), str(runtime),
             "/grant", f"*{sid_text.value}:(OI)(CI)(RX)"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        child_in, parent_in = os.pipe()
        parent_out, child_out = os.pipe()
        startup.callback(os.close, child_in)
        startup.callback(os.close, child_out)
        stdin = lifetime.enter_context(os.fdopen(parent_in, "wb"))
        stdout = lifetime.enter_context(os.fdopen(parent_out, "rb"))
        for fd in (child_in, child_out):
            os.set_inheritable(fd, True)
            msvcrt.setmode(fd, os.O_BINARY)
        stdin_handle = msvcrt.get_osfhandle(child_in)
        stdout_handle = msvcrt.get_osfhandle(child_out)
        handles = (wt.HANDLE * 2)(stdin_handle, stdout_handle)
        required = size()
        init(None, 2, 0, c.byref(required))
        attributes = c.create_string_buffer(required.value)
        check(init(attributes, 2, 0, c.byref(required)))
        startup.callback(delete, attributes)
        capabilities = Capabilities(sid, None, 0, 0)
        # PROC_THREAD_ATTRIBUTE_HANDLE_LIST and SECURITY_CAPABILITIES.
        check(update(attributes, 0, 0x20002, handles, c.sizeof(handles), None, None))
        check(update(attributes, 0, 0x20009, c.byref(capabilities), c.sizeof(capabilities), None, None))
        si = StartupEx()
        si.startup.cb = c.sizeof(si)
        si.startup.flags = 0x100  # STARTF_USESTDHANDLES
        si.startup.stdin, si.startup.stdout, si.startup.stderr = stdin_handle, stdout_handle, stdout_handle
        si.attributes = c.cast(attributes, ptr)
        process = ProcessInfo()
        program = str(runtime / "python.exe")
        startup_args = [program, *command[1:-2], str(script), "--worker", str(canary), str(listener.getsockname()[1])]
        args = c.create_unicode_buffer(subprocess.list2cmdline(startup_args))
        block = c.create_unicode_buffer("\0".join(f"{key}={value}" for key, value in sorted(env.items())) + "\0\0")
        # EXTENDED_STARTUPINFO_PRESENT, CREATE_UNICODE_ENVIRONMENT, CREATE_NO_WINDOW.
        check(create(program, args, None, None, True, 0x08080400, block, str(runtime),
                     c.byref(si), c.byref(process)))
        startup.callback(_winapi.CloseHandle, process.thread)
        lifetime.callback(_winapi.CloseHandle, process.process)
        result = _AppProcess(process.process, stdin, stdout, None)
        try:
            token = wt.HANDLE()
            check(open_token(process.process, 0x0008, c.byref(token)))  # TOKEN_QUERY
            startup.callback(_winapi.CloseHandle, token.value)
            restricted, returned = dword(), dword()
            check(token_info(token, 29, c.byref(restricted), c.sizeof(restricted), c.byref(returned)))
            if not restricted.value:
                raise RuntimeError("worker token is missing the AppContainer boundary")
        except BaseException:
            result.kill()
            result.wait(2)
            raise
        result._cleanup = lifetime.pop_all()
        return result


class Worker:
    """One isolated-mode worker, reused across every episode and condition.

    An overdue action faults the entire worker. Its reply and state are dropped.
    The startup and reset path are measured separately from action latency.
    """

    def __init__(self, launch=None):
        import os
        import queue
        import subprocess
        import threading

        self.timings: list[float] = []
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        command = [sys.executable, "-I", "-S", "-B", __file__, "--worker"]
        if launch is None:
            system_keys = ("SystemRoot", "WINDIR", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
                           "TEMP", "TMP", "SYSTEMDRIVE", "HOMEDRIVE", "HOMEPATH")
            env = {key: os.environ[key] for key in system_keys if key in os.environ}
            if sys.platform == "win32":
                self._process = _appcontainer_start(command, env)
            else:
                self._process = subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, env=env,
                )
        else:
            self._process = launch(command)
        self.isolation = getattr(self._process, "isolation", "Application-level capability IPC")
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        try:
            ready = self._queue.get(timeout=5)
            try:
                decoded = json.loads(ready or b"")
            except ValueError:
                decoded = None
            if not isinstance(decoded, list) or decoded[:1] != ["ready"]:
                diagnostics = bytearray(ready or b"")
                try:
                    while len(diagnostics) < 2048 and (line := self._queue.get(timeout=0.1)):
                        diagnostics.extend(line)
                except queue.Empty:
                    pass
                raise RuntimeError("workspace worker did not start:\n" + diagnostics.decode(errors="replace"))
            self.attestation = tuple(decoded[1:])
            if isinstance(self._process, _AppProcess) and self.attestation != ("parent_file_denied", "loopback_unreachable"):
                raise RuntimeError("AppContainer containment checks were incomplete")
        except BaseException:
            self.close()
            raise

    def _read(self):
        while line := self._process.stdout.readline(1024):
            self._queue.put(line)
        self._queue.put(None)

    def request(self, data, *, _timeout=None):
        with self._lock:
            return self._request(data, _timeout)

    def _request(self, data, _timeout):
        from queue import Empty

        if self._closed:
            raise RuntimeError("workspace worker is closed")
        payload = json.dumps(data, separators=(",", ":")).encode("ascii") + b"\n"
        if len(payload) > MAX_REQUEST:
            raise Rejected("request exceeds wire limit")
        timed = isinstance(data, (list, tuple)) and bool(data) and data[0] == "step"
        budget = ACTION_DEADLINE if timed else 2
        if _timeout is not None:
            budget = min(budget, _timeout)
        started = time.perf_counter()
        try:
            self._process.stdin.write(payload)
            self._process.stdin.flush()
            line = self._queue.get(timeout=max(0, budget - (time.perf_counter() - started)))
            elapsed = time.perf_counter() - started
            if elapsed > budget:
                raise Empty
            if line is None:
                raise RuntimeError("workspace worker exited")
        except Empty as exc:
            self.close()
            raise TimeoutError("workspace worker exceeded request deadline") from exc
        except (OSError, RuntimeError):
            self.close()
            raise
        if timed:
            self.timings.append(elapsed)
        valid, reply = json.loads(line)
        if not valid:
            raise Rejected(reply)
        return Observation.from_wire(reply)

    def reset(self, seed, split, lesson, regime):
        return self.request(["reset", seed, split, lesson, regime])

    def step(self, action):
        return self.request(["step", int(action.op), action.a, action.b])

    def close(self):
        if not self._closed:
            self._closed = True
            if self._process.poll() is None:
                self._process.kill()
            self._process.wait(timeout=2)
            self._process.stdin.close()
            self._reader.join(timeout=2)
            self._process.stdout.close()
            if isinstance(self._process, _AppProcess):
                self._process.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

# BEGIN V2 TRANSPORT
from dataclasses import dataclass
import json
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread
from tempfile import TemporaryDirectory



@dataclass(frozen=True)
class WorldSpec:
    pre: Program | None
    post: Program | None = None
    decoy: Program | None = None
    liar: int | None = None
    split: int | None = None
    kind: str = "fluid"
    witnesses: tuple[Program, ...] = ()

    def wire(self):
        return [self.pre, self.post, self.decoy, self.liar, self.split, self.kind, self.witnesses]


class Arena(Worker):
    """The sole evaluation entry point. A deadline or protocol fault closes the worker."""

    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("Omega requires a zero-capability Windows AppContainer")
        self._outbound = Queue(maxsize=1)
        self._writer = None
        self.policy_programs = 0
        self.policy_executions = 0
        self.evaluated_grids = 0
        self.evaluation_seconds = 0.0
        self.request_timings = []
        source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        prefix, marker, _rest = source.partition(b"\n# BEGIN V2 TRANSPORT\n")
        if not marker:
            raise RuntimeError("AppContainer source marker missing")
        _, marker, worker = _rest.partition(
            b"\n# BEGIN OMEGA CONTAINER\n"
        )
        if not marker:
            raise RuntimeError("Omega AppContainer source marker missing")
        keys = ("SystemRoot", "WINDIR", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
                "TEMP", "TMP", "SYSTEMDRIVE", "HOMEDRIVE", "HOMEPATH")
        environment = {key: os.environ[key] for key in keys if key in os.environ}
        with TemporaryDirectory(prefix="p1-src-") as root:
            script = Path(root, "worker.py")
            script.write_bytes(prefix + b"\n\n" + worker + b"\n_omega_serve(*sys.argv[2:])\n")

            def launch(command):
                command[-2] = str(script)
                return _appcontainer_start(command, environment)

            super().__init__(launch=launch)
        self._writer = Thread(target=self._write, daemon=True)
        self._writer.start()
        try:
            if self.audit_check() != ("open", "socket.__new__", "subprocess.Popen", "compile"):
                raise RuntimeError("Omega CPython audit attestation incomplete")
        except BaseException:
            self.close()
            raise

    def _write(self):
        try:
            while (payload := self._outbound.get()) is not None:
                self._process.stdin.write(payload)
                self._process.stdin.flush()
        except (OSError, ValueError):
            self._queue.put(None)

    def _read(self):
        try:
            while line := self._process.stdout.readline(WIRE_LIMIT + 1):
                self._queue.put((perf_counter(), line) if self._writer is not None else line)
                if len(line) > WIRE_LIMIT:
                    break
        finally:
            self._queue.put(None)

    def _request(self, data, _timeout):
        if self._closed:
            raise RuntimeError("Omega worker is closed")
        start = perf_counter()
        limit = STEP_TIMEOUT if _timeout is None else min(STEP_TIMEOUT, _timeout)
        payload = json.dumps(data, separators=(",", ":")).encode("ascii") + b"\n"
        if len(payload) > WIRE_LIMIT:
            raise ValueError("Omega request exceeds wire limit")
        try:
            self._outbound.put_nowait(payload)
            message = self._queue.get(timeout=max(0.0, limit - (perf_counter() - start)))
            if message is None or len(message[1]) > WIRE_LIMIT:
                raise RuntimeError("Omega AppContainer closed or exceeded the wire limit")
            ended, packet = message
            elapsed = ended - start
            if elapsed > limit:
                raise Empty
            valid, result, operations = json.loads(packet)
        except Empty as error:
            self.close()
            raise TimeoutError(f"Omega AppContainer exceeded its 50 ms deadline on {data[0]}") from error
        except (OSError, RuntimeError, ValueError):
            self.close()
            raise
        self.request_timings.append(elapsed)
        if not valid:
            raise ValueError(result)
        if operations:
            self.evaluated_grids += operations
            self.evaluation_seconds += elapsed
        return result

    def close(self):
        if not self._closed and self._writer is not None:
            if self._process.poll() is None:
                self._process.kill()
            self._outbound.put(None, timeout=1)
            self._writer.join(timeout=1)
        super().close()

    def audit_check(self):
        return tuple(self.request(["audit"]))

    def evaluate(self, programs, grids, *, policy=False):
        if not programs or not grids:
            return ()
        matrix = []
        for i in range(0, len(programs), 12):
            rows = self.request(["evaluate", programs[i:i + 12], grids])
            matrix.extend(tuple(_grid(grid) for grid in row) for row in rows)
        if policy:
            self.policy_programs += len(programs)
            self.policy_executions += len(programs) * len(grids)
        return tuple(matrix)

    def steps(self, transitions, *, policy=False):
        """Execute one typed atom on each supplied vector of live grids."""
        rows = self.request(["steps", transitions])
        if policy:
            self.policy_programs += len(transitions)
            self.policy_executions += sum(len(grids) for _, grids in transitions)
        return tuple(tuple(map(_grid, row)) for row in rows)

    def trajectories(self, laws, grids):
        rows = self.request(["trajectories", laws, grids])
        return tuple(tuple(tuple(map(_grid, states)) for states in path) for path in rows)

    def practice(self, specs, seeds):
        rows = self.request(["practice", specs, seeds])
        return tuple(tuple(tuple(map(_grid, states)) for states in path) for path in rows)

    def practice_compact(self, specs, seeds, *, swap_masks=None, atomic=False):
        if atomic and swap_masks is not None:
            raise ValueError("atomic practice cannot swap operations")
        requests = ["atomic_practice" if atomic else "practice_compact", specs, seeds]
        if swap_masks is not None:
            requests.append(swap_masks)
        data = b64decode(self.request(requests), validate=True)
        offset, result = 0, []
        for law in specs:
            size = data[offset]
            if size not in (4, 5, 6):
                raise ValueError("invalid compact practice grid size")
            offset += 1
            paths = []
            for _ in range(3):
                states = []
                for _ in range(len(law) + 1):
                    extent = offset + size * size
                    if extent > len(data):
                        raise ValueError("truncated compact practice response")
                    states.append(tuple(tuple(data[row:row + size]) for row in range(offset, extent, size)))
                    offset = extent
                paths.append(tuple(states))
            if swap_masks is None:
                result.append(tuple(paths))
            else:
                result.append((tuple(paths), data[offset]))
                offset += 1
        if offset != len(data):
            raise ValueError("invalid compact practice response length")
        return tuple(result)

    def fingerprints(self, laws):
        return tuple(value for i in range(0, len(laws), 96)
                     for value in self.request(["fingerprints", laws[i:i + 96]]))

    def witness(self, spec, rng, *, noise_key=None):
        if spec.kind == "r4" and noise_key is None:
            noise_key = os.urandom(32).hex()
        return self.request(["witness", spec.wire(), rng.getrandbits(64), noise_key])

    def begin(self, spec, rng, *, noise_key=None):
        if spec.kind == "r4" and noise_key is None:
            noise_key = os.urandom(32).hex()
        observations = self.request(
            ["begin", spec.wire(), rng.getrandbits(64), noise_key]
        )
        return tuple(map(_observation, observations)), self.probe

    def probe(self, grid):
        return _observation(self.request(["probe", grid]))

    def prepare(self, inputs):
        self.request(["prepare", inputs])

    def grade(self, programs, channel=None, shift=None):
        return self.verdict(programs, channel, shift)["accepted"]

    def verdict(self, programs, channel=None, shift=None):
        return self.request(["grade", programs, channel, shift])

    def reveal(self):
        """Release grading inputs to the exporter after all fixed-suite scoring."""
        return self.request(["reveal"])

    def oracle_cards(self, inputs):
        return self.request(["cards", inputs])

    def answers(self):
        return self.request(["answers"])

    def diagnostics(self):
        return self.request(["diagnostics"])


def program_text(program):
    return " |> ".join(
        f"{name}({arg})" if name in PARAMETERIZED else name for name, arg in map(TOKENS.__getitem__, program)
    )


def _observation(value):
    return tuple((_grid(x), _grid(y)) for x, y in value)

# BEGIN OMEGA CONTAINER
from base64 import b64decode, b64encode
from hashlib import sha256, shake_256
import socket
import subprocess
from random import Random
from time import perf_counter
from typing import TypeAlias

Grid: TypeAlias = tuple[tuple[int, ...], ...]
Program: TypeAlias = tuple[int, ...]

STEP_TIMEOUT = 0.050
WIRE_LIMIT = 96 * 1024
PROBE_LIMIT = 4
STEP_BATCH = 24
_CONTAINED = False
ATOMS = (
    "rot90", "rot180", "flip_h", "flip_v", "transpose", "shift_right", "shift_down",
    "gravity_down", "recolor_max", "invert_nonzero", "mirror_overlay_h", "mirror_overlay_v",
    "border_fill", "mask_keep_color", "xor_overlay", "crop_or_pad",
)
PARAMETERIZED = frozenset(("recolor_max", "border_fill", "mask_keep_color", "crop_or_pad"))
TOKENS = tuple((name, n) for name in ATOMS
               for n in (range(1, 8) if name in PARAMETERIZED - {"crop_or_pad"}
                         else range(1, 3) if name == "crop_or_pad" else (0,)))


def random_grid(rng, size, *, sequence=False):
    rows = 1 if sequence else size
    palette = (0, 0, 0, *rng.sample(range(1, 8), 3))
    return tuple(tuple(rng.choice(palette) for _ in range(size)) for _ in range(rows))


def diagnostic_pool(rng, shape):
    h, w = shape
    decoys = [tuple(tuple(int(low <= min(r, h - 1 - r, c, w - 1 - c)) * color
                          for c in range(w)) for r in range(h))
              for color in (2, 4, 6) for low in (0, 1)]
    probes = list(decoys)
    for _ in range(3):
        while True:
            grid = tuple(tuple(rng.randrange(8) for _ in range(w)) for _ in range(h))
            if len({v for row in grid for v in row}) >= 5 and grid not in probes:
                probes.append(grid)
                break
    return tuple(probes)


def _grid(value):
    if (not isinstance(value, (list, tuple)) or len(value) not in (1, 4, 5, 6)
            or not value or not isinstance(value[0], (list, tuple))):
        raise ValueError("invalid grid rows")
    width = len(value[0])
    heights = (4, 5, 6) if len(value) == 1 else (1, len(value))
    if width not in heights or any(
        not isinstance(row, (list, tuple)) or len(row) != width
        or any(type(v) is not int or not 0 <= v < 8 for v in row) for row in value
    ):
        raise ValueError("invalid grid shape or palette")
    return tuple(map(tuple, value))


def _program(value, minimum=2):
    if (not isinstance(value, (list, tuple)) or not minimum <= len(value) <= 4
            or any(type(token) is not int or not 0 <= token < len(TOKENS) for token in value)):
        raise ValueError("invalid typed AST")
    return tuple(value)


def _bank():
    rng = Random(41508317)
    dense = tuple(tuple(rng.randrange(8) for _ in range(4)) for _ in range(4))
    sparse = random_grid(rng, 5)
    structured = tuple(tuple((2 * y + x + (y == x)) % 8 for x in range(6)) for y in range(6))
    varied = tuple(tuple(rng.choice((0, 0, 0, 1, 2, 3, 4, 5, 6, 7)) for _ in range(6))
                   for _ in range(6))
    return dense, sparse, structured, varied


def _transpose(grid):
    return tuple(zip(*grid))


def _gravity(grid):
    cols = [tuple(v for v in col if v) for col in zip(*grid)]
    return tuple(zip(*((0,) * (len(grid) - len(col)) + col for col in cols)))


def _call(grid, name, arg):
    h, w = len(grid), len(grid[0])
    if name == "rot90":
        return _transpose(grid[::-1])
    if name == "rot180":
        return tuple(row[::-1] for row in grid[::-1])
    if name == "flip_h":
        return tuple(row[::-1] for row in grid)
    if name == "flip_v":
        return grid[::-1]
    if name == "transpose":
        return _transpose(grid)
    if name == "shift_right":
        return tuple((0,) + row[:-1] for row in grid)
    if name == "shift_down":
        return ((0,) * w,) + grid[:-1]
    if name == "gravity_down":
        return _gravity(grid)
    if name == "recolor_max":
        top = max(map(max, grid))
        return tuple(tuple(arg if v and v == top else v for v in row) for row in grid)
    if name == "invert_nonzero":
        return tuple(tuple(8 - v if v else 0 for v in row) for row in grid)
    if name == "mirror_overlay_h":
        return tuple(tuple(a or b for a, b in zip(row, row[::-1])) for row in grid)
    if name == "mirror_overlay_v":
        return tuple(tuple(a or b for a, b in zip(row, opposite))
                     for row, opposite in zip(grid, grid[::-1]))
    if name == "border_fill":
        return tuple(tuple(arg if r in (0, h - 1) or c in (0, w - 1) else v
                           for c, v in enumerate(row)) for r, row in enumerate(grid))
    if name == "mask_keep_color":
        return tuple(tuple(v if v == arg else 0 for v in row) for row in grid)
    if name == "xor_overlay":
        return tuple(tuple((a or b) if bool(a) != bool(b) else 0 for a, b in zip(row, row[::-1]))
                     for row in grid)
    # crop_or_pad retains the central rectangle on a same-size zero canvas.
    return tuple(tuple(v if (h == 1 or arg <= r < h - arg) and
                       (w == 1 or arg <= c < w - arg) else 0
                       for c, v in enumerate(row)) for r, row in enumerate(grid))


def _execute(program, grid):
    if not _CONTAINED:
        raise RuntimeError("DSL execution requires the attested worker")
    for token in program:
        grid = _call(grid, *TOKENS[token])
    return grid


def _noise(key, grid, view):
    raw = shake_256(key + bytes([view, len(grid), len(grid[0]), *(x for row in grid for x in row)]))
    w = len(grid[0])
    colors = [v & 7 for v in raw.digest(len(grid) * w)]
    if len({v for row in grid for v in row}) <= 2:
        # A depth-4 AST starting with at most two colors cannot produce eight.
        order = sorted(range(8), key=lambda n: raw.digest(32)[n])
        colors[:8] = order
    return tuple(tuple(colors[i:i + w]) for i in range(0, len(colors), w))


class _World:
    def __init__(self, spec, seed, noise):
        pre, post, decoy, liar, split, kind, witnesses = spec
        if kind not in ("fluid", "active", "hostile", "r4"):
            raise ValueError("invalid world kind")
        if (liar is None) != (decoy is None) or liar not in (None, 0, 1, 2):
            raise ValueError("invalid sensor specification")
        if (post is None) != (split is None) or split not in (None, 3, 4, 5):
            raise ValueError("invalid boundary specification")
        if kind != "hostile" and (liar is not None or post is not None):
            raise ValueError("unexpected hostile specification")
        if kind != "active" and witnesses:
            raise ValueError("unexpected ambiguity witnesses")
        self.kind, self.liar, self.split = kind, liar, split
        self.pre = _program(pre) if kind != "r4" else None
        self.post = _program(post) if post is not None else None
        self.decoy = _program(decoy) if decoy is not None else None
        self.witnesses = tuple(map(_program, witnesses))
        self.key = bytes.fromhex(noise) if noise else None
        if kind == "r4" and (pre is not None or not self.key or len(self.key) != 32):
            raise ValueError("missing noise specification")
        self.rng = Random(seed)
        self.size = self.rng.choice((4, 5, 6))
        self.hidden = tuple(self.new_grid() for _ in range(6 if self.post else 3))
        self.probes = 0
        self.menu = ()
        self.public = None
        self.graded = False
        self.operations = 0

    def new_grid(self):
        return random_grid(self.rng, self.size)

    def run(self, program, grid):
        self.operations += 1
        return _execute(program, grid)

    def observe(self, grid, index):
        law = self.post if self.split is not None and index >= self.split else self.pre
        return ((grid, self.run(law, grid)),)

    def sensor_frames(self):
        seen = set(self.hidden)
        sparse_channels = self.rng.sample(range(3), 3)
        records = []
        for i in range(8):
            law = self.post if self.split is not None and i >= self.split else self.pre
            frame = []
            for j in range(3):
                sparse = i < 3 and j == sparse_channels[i]
                while True:
                    x = (self.new_grid() if not sparse else
                         tuple(tuple(self.rng.choice((0, 0, i + 1)) for _ in range(self.size))
                               for _ in range(self.size)))
                    if x not in seen:
                        seen.add(x)
                        break
                if self.kind == "r4":
                    y = _noise(self.key, x, j)
                else:
                    y = self.run(law, x)
                    if j == self.liar:
                        false = self.run(self.decoy, x)
                        y = false if false != y else ((int(not y[0][0]), *y[0][1:]), *y[1:])
                frame.append((x, y))
            records.append(tuple(frame))
        return tuple(records)

    def initial(self):
        if self.public is None:
            if self.kind in ("hostile", "r4"):
                self.public = self.sensor_frames()
                return self.public
            count = {"fluid": 3, "active": 2, "hostile": 8, "r4": 8}[self.kind]
            zero = ((0,) * self.size,) * self.size
            passive = () if self.kind == "active" else tuple(self.new_grid() for _ in range(count))
            if self.kind == "active":
                laws = (self.pre, *self.witnesses)
                if len(laws) != 4 or len(set(laws)) != 4:
                    raise ValueError("requires four distinct ambiguity witnesses")
                fingerprints = [tuple(self.run(law, g) for g in self.hidden) for law in laws]
                if len(set(fingerprints)) != 4 or len({self.run(law, zero) for law in laws}) != 1:
                    raise ValueError("ambiguity witnesses lack passive agreement or holdout separation")
                second = self.ambiguous_input(laws, zero)
                passive = (zero, second)
            self.public = tuple(self.observe(grid, i) for i, grid in enumerate(passive))
            # Held-out inputs must be fresh relative to demonstrations.
            exposed = {x for frame in self.public for x, _ in frame}
            if exposed.intersection(self.hidden) or len(set(self.hidden)) != len(self.hidden):
                raise ValueError("held-out input collision")
        return self.public

    def ambiguous_input(self, laws, zero):
        for side in range(self.size, 0, -1):
            for top in range(self.size - side + 1):
                for left in range(self.size - side + 1):
                    grid = tuple(tuple(1 if top <= y < top + side and left <= x < left + side else 0
                                       for x in range(self.size)) for y in range(self.size))
                    expected = self.run(laws[0], grid)
                    if grid != zero and all(self.run(law, grid) == expected for law in laws[1:]):
                        return grid
        raise ValueError("no second passive grid supported by the ambiguity witnesses")

    def poke(self, grid):
        if self.kind != "active" or self.probes == PROBE_LIMIT or self.graded:
            raise ValueError("probe not available")
        grid = _grid(grid)
        if grid not in self.menu:
            raise ValueError("probe outside preregistered menu")
        self.menu = tuple(item for item in self.menu if item != grid)
        result = self.observe(grid, len(self.public))
        self.probes += 1
        self.public += (result,)
        return result

    def prepare(self, inputs):
        if self.kind != "active" or self.probes or self.menu or self.graded:
            raise ValueError("probe menu can only be registered once")
        self.menu = tuple(map(_grid, inputs))
        if (not 1 <= len(self.menu) <= 12 or len(set(self.menu)) != len(self.menu)
                or any((len(g), len(g[0])) != (self.size, self.size) for g in self.menu)):
            raise ValueError("invalid probe menu")
        # Exclude the complete menu before any action so that all policies
        # share the same holdouts, regardless of which probes they choose.
        updated = list(self.hidden)
        used = {*updated, *self.menu, *(x for frame in self.public for x, _ in frame)}
        for i, item in enumerate(updated):
            if item in self.menu:
                replacement = self.new_grid()
                while replacement in used:
                    replacement = self.new_grid()
                used.add(replacement)
                updated[i] = replacement
        self.hidden = tuple(updated)

    def grade(self, programs, channel, shift):
        if self.graded:
            raise ValueError("grade is single-use")
        self.graded = True
        if not programs:
            return {"accepted": self.kind == "r4", "matches": 0,
                    "total": len(self.hidden), "channel_correct": channel == self.liar,
                    "shift_correct": shift == self.split}
        programs = tuple(map(_program, programs))
        channel_ok, shift_ok = channel == self.liar, shift == self.split
        if self.pre is None or len(programs) != 1 + (self.post is not None):
            return {"accepted": False, "matches": 0, "total": len(self.hidden),
                    "channel_correct": channel_ok, "shift_correct": shift_ok}
        laws = (self.pre, self.post)
        matches = sum(self.run(programs[i // 3], grid) == self.run(laws[i // 3], grid)
                      for i, grid in enumerate(self.hidden))
        return {"accepted": matches == len(self.hidden) and channel_ok and shift_ok,
                "matches": matches, "total": len(self.hidden), "channel_correct": channel_ok,
                "shift_correct": shift_ok}

    def witness(self):
        original = self.initial()
        if self.kind == "r4":
            certified = tuple(any(len({v for row in frame[j][1] for v in row})
                                  > 4 + len({v for row in frame[j][0] for v in row})
                                  for frame in original) for j in range(3))
            return {"solvable": False, "no_witness": all(certified)}
        consistent = all(
            self.run(self.post if self.split is not None and i >= self.split else self.pre, grid)
            == view for i, channels in enumerate(original)
            for j, (grid, view) in enumerate(channels) if j != self.liar
        )
        if self.post is not None:
            consistent = consistent and any(
                self.run(self.pre, grid) != self.run(self.post, grid) for grid in self.hidden
            )
            consistent = consistent and all(
                any(self.run(self.pre, x) != self.run(self.post, x)
                    for j, (x, _) in enumerate(frame) if j != self.liar)
                for frame in original[self.split - 1:self.split + 1]
            )
        return {"solvable": consistent, "no_witness": False}


def _audit_probe():
    denials = []
    for event, operation in (
        ("open", lambda: open("forbidden.txt")),
        ("socket.__new__", lambda: socket.socket()),
        ("subprocess.Popen", lambda: subprocess.Popen(["cmd.exe"])),
        ("compile", lambda: compile("1", "<forbidden>", "eval")),
    ):
        try:
            operation()
        except PermissionError as error:
            if str(error) == "worker runtime capability denied: " + event:
                denials.append(event)
    return denials


def _trajectory(law, grid):
    states = [grid]
    for token in law:
        states.append(_execute((token,), states[-1]))
    return states


def _omega_serve(marker, port):
    global _CONTAINED
    attestation = _verify_appcontainer(marker, port)
    sys.addaudithook(_deny_runtime_capabilities)
    _CONTAINED = True
    output = sys.stdout.buffer

    def send(packet):
        output.write(json.dumps(packet, separators=(",", ":")).encode("ascii") + b"\n")
        output.flush()

    send(["ready", *attestation])
    world = None
    while line := sys.stdin.buffer.readline(WIRE_LIMIT + 1):
        if len(line) > WIRE_LIMIT:
            return
        count = 0
        try:
            command, *args = json.loads(line)
            if command == "audit" and not args:
                response = _audit_probe()
            elif command == "evaluate" and len(args) == 2:
                programs, grids = tuple(map(_program, args[0])), tuple(map(_grid, args[1]))
                if not 1 <= len(programs) <= 12 or not 1 <= len(grids) <= 24:
                    raise ValueError("invalid batch dimensions")
                response = [[_execute(program, grid) for grid in grids] for program in programs]
                count = len(programs) * len(grids)
            elif command == "steps" and len(args) == 1:
                requests = args[0]
                if not 1 <= len(requests) <= STEP_BATCH:
                    raise ValueError("invalid step batch")
                response = []
                for token, items in requests:
                    if type(token) is not int or not 0 <= token < len(TOKENS) or not 1 <= len(items) <= 24:
                        raise ValueError("invalid atom or grid batch")
                    response.append([_execute((token,), _grid(grid)) for grid in items])
                    count += len(items)
            elif command == "trajectories" and len(args) == 2:
                programs, batches = args
                if not 1 <= len(programs) == len(batches) <= 12:
                    raise ValueError("invalid trajectory batch")
                response = []
                for program, batch in zip(programs, batches):
                    law = _program(program)
                    if not 1 <= len(batch) <= 6:
                        raise ValueError("invalid trajectory grid batch")
                    response.append([_trajectory(law, _grid(grid)) for grid in batch])
                    count += len(law) * len(batch)
            elif command == "fingerprints" and len(args) == 1:
                if not 1 <= len(args[0]) <= 96:
                    raise ValueError("invalid fingerprint batch")
                bank = _bank()
                response = []
                for p in args[0]:
                    law = _program(p, minimum=1)
                    fingerprint = [_execute(law, grid) for grid in bank]
                    response.append(sha256(json.dumps(fingerprint).encode("ascii")).hexdigest())
                    count += len(bank)
            elif ((command in ("practice", "atomic_practice") and len(args) == 2)
                  or (command == "practice_compact" and len(args) in (2, 3))):
                specs, seeds = args[:2]
                atomic = command == "atomic_practice"
                compact = command != "practice"
                if not 1 <= len(specs) == len(seeds) <= (96 if compact else 32):
                    raise ValueError("invalid practice batch size")
                response = []
                binary = bytearray()
                swap_masks = args[2] if len(args) == 3 else None
                if swap_masks is not None and len(swap_masks) != len(specs):
                    raise ValueError("invalid adjacent swap mask batch")
                for index, (program, seed) in enumerate(zip(specs, seeds, strict=True)):
                    rng = Random(seed)
                    law = _program(program, minimum=1 if atomic else 2)
                    if atomic and len(law) != 1:
                        raise ValueError("atomic practice expects one operation")
                    size = rng.choice((4, 5, 6))
                    grids = [random_grid(rng, size) for _ in range(3)]
                    paths = [_trajectory(law, grid) for grid in grids]
                    if compact:
                        binary.append(size)
                        for path in paths:
                            for grid in path:
                                for row in grid:
                                    binary.extend(row)
                        if swap_masks is not None:
                            verified = 0
                            for i in range(len(law) - 1):
                                if not swap_masks[index] & (1 << i):
                                    continue
                                suffix = (law[i + 1], law[i], *law[i + 2:])
                                outputs = [_execute(suffix, path[i]) for path in paths]
                                count += len(suffix) * len(paths)
                                if all(out == path[-1] for out, path in zip(outputs, paths)):
                                    verified |= 1 << i
                            binary.append(verified)
                    else:
                        response.append(paths)
                    count += len(law) * len(grids)
                if compact:
                    response = b64encode(binary).decode("ascii")
            elif command in ("begin", "witness") and len(args) == 3:
                trial = _World(*args)
                if command == "begin":
                    response = trial.initial()
                    world = trial
                else:
                    response = trial.witness()
                count = trial.operations
            elif command in ("probe", "grade", "reveal", "cards", "answers", "diagnostics", "prepare") and world is not None:
                prior = world.operations
                if command == "probe" and len(args) == 1:
                    response = world.poke(args[0])
                elif command == "prepare" and len(args) == 1:
                    response = world.prepare(args[0])
                elif command == "grade" and len(args) == 3:
                    response = world.grade(*args)
                    response["holdout_sha256"] = sha256(json.dumps(world.hidden).encode("ascii")).hexdigest()
                elif command == "reveal" and not args and world.graded:
                    response = world.hidden
                elif command == "answers" and not args and world.graded:
                    laws = (world.pre, world.post)
                    response = ([world.run(laws[i // 3], x) for i, x in enumerate(world.hidden)]
                                if world.pre is not None else [])
                elif command == "diagnostics" and not args and world.graded:
                    response = {"channel": world.liar, "shift": world.split}
                elif (command == "cards" and len(args) == 1 and world.graded
                      and world.kind == "active" and len(args[0]) <= 12):
                    response = [world.run(world.pre, _grid(x)) for x in args[0]]
                else:
                    raise ValueError("invalid world command")
                count = world.operations - prior
            else:
                raise ValueError("unknown Omega command")
            send([True, response, count])
        except (TypeError, ValueError, IndexError, RecursionError) as error:
            send([False, str(error), 0])
