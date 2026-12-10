"""Closed grid evaluation protocol hosted by a zero capability Windows AppContainer.

The first section embeds the AppContainer transport so this package needs
no module outside the release layout. The child image built at runtime is
assembled from the embedded transport section, the sibling dsl.py file,
and the protocol section at the end of this file.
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

# BEGIN V3 TRANSPORT
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from queue import Empty, Queue
import os
import sys
from tempfile import TemporaryDirectory
from threading import RLock, Thread
from time import perf_counter

from .dsl import Grid, Program, PRIMITIVES, validate_grid, validate_program


WIRE_LIMIT = 96 * 1024
REQUEST_SECONDS = 0.075
DENIALS = ("open", "socket.__new__", "subprocess.Popen", "compile")


@dataclass(frozen=True)
class WorkerAttestation:
    appcontainer: bool
    parent_file_denied: bool
    loopback_unreachable: bool
    audit_denials: tuple[str, ...]
    worker_sha256: str


@dataclass(frozen=True)
class WorkCounters:
    primitive_tickets: int
    grid_executions: int
    evaluated_grids: int
    request_count: int
    max_request_ms: float


@dataclass(frozen=True)
class EvalBatch:
    outputs: tuple[tuple[Grid, ...], ...]
    primitive_tickets: int
    grid_executions: int
    noop_programs: tuple[Program, ...]


class _V3Transport(Worker):
    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("V3 needs the Windows AppContainer")
        self._outbound = Queue(maxsize=1)
        self._writer = None
        self.requests = 0
        self.max_seconds = 0.0
        source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
        prefix, delimiter, _transport = source.partition(b"\n# BEGIN V3 TRANSPORT\n")
        _, delimiter2, protocol = source.partition(b"\n# BEGIN V3 APPCONTAINER\n")
        if not delimiter or not delimiter2:
            raise RuntimeError("AppContainer source boundary missing")
        semantics = Path(__file__).with_name("dsl.py").read_bytes().replace(b"\r\n", b"\n")
        limits = (f"\nimport json\nimport socket\nimport subprocess\n"
                  f"V3_WIRE_LIMIT = {WIRE_LIMIT}\nV3_AUDIT_EVENTS = {DENIALS!r}\n").encode()
        image = b"\n\n".join((prefix, semantics, limits, protocol, b"_v3_serve(*sys.argv[2:])\n"))
        self.worker_sha256 = sha256(image).hexdigest()
        keys = ("SystemRoot", "WINDIR", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
                "TEMP", "TMP", "SYSTEMDRIVE", "HOMEDRIVE", "HOMEPATH")
        environment = {key: os.environ[key] for key in keys if key in os.environ}
        with TemporaryDirectory(prefix="p1-src-") as root:
            script = Path(root, "worker.py")
            script.write_bytes(image)

            def launch(command):
                command[-2] = str(script)
                return _appcontainer_start(command, environment)

            super().__init__(launch=launch)
        self._writer = Thread(target=self._write, daemon=True)
        self._writer.start()
        try:
            audit = tuple(self.request(["audit"]))
            if tuple(self.attestation) != ("parent_file_denied", "loopback_unreachable") or audit != DENIALS:
                raise RuntimeError("V3 AppContainer denial or audit attestation incomplete")
            self.verified = WorkerAttestation(True, True, True, audit, self.worker_sha256)
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            while line := self._process.stdout.readline(WIRE_LIMIT + 1):
                self._queue.put((perf_counter(), line) if self._writer is not None else line)
                if len(line) > WIRE_LIMIT:
                    break
        finally:
            self._queue.put(None)

    def _write(self):
        try:
            while (payload := self._outbound.get()) is not None:
                self._process.stdin.write(payload)
                self._process.stdin.flush()
        except (OSError, ValueError):
            self._queue.put(None)

    def _request(self, data, _timeout):
        if self._closed:
            raise RuntimeError("V3 AppContainer is closed")
        start = perf_counter()
        limit = REQUEST_SECONDS if _timeout is None else min(_timeout, REQUEST_SECONDS)
        payload = json.dumps(data, separators=(",", ":")).encode("ascii") + b"\n"
        if len(payload) > WIRE_LIMIT:
            raise ValueError("V3 request exceeds its wire bound")
        try:
            self._outbound.put_nowait(payload)
            message = self._queue.get(timeout=max(0.0, limit - (perf_counter() - start)))
            if message is None or len(message[1]) > WIRE_LIMIT:
                raise RuntimeError("V3 AppContainer closed or exceeded its wire bound")
            ended, packet = message
            elapsed = ended - start
            self.requests += 1
            self.max_seconds = max(self.max_seconds, elapsed)
            if elapsed >= limit:
                raise Empty
            status, result = json.loads(packet)
            if status is not True:
                raise RuntimeError(f"V3 AppContainer protocol error: {result}")
            return result
        except Empty as error:
            self.close()
            raise TimeoutError(f"V3 AppContainer request {data[0]!r} did not stay below {1000*limit:g} ms") from error
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self._closed and self._writer is not None:
            if self._process.poll() is None:
                self._process.kill()
            self._outbound.put(None, timeout=1)
            self._writer.join(timeout=1)
        super().close()


_EXPANDING = {i for i, name in enumerate(PRIMITIVES) if name.startswith(("pad_border", "tile_", "scale_"))}


def _work_bound(program, grids, trace):
    cells = 0
    for grid in grids:
        area = len(grid) * len(grid[0])
        for atom in program:
            if atom in _EXPANDING:
                area = min(900, 4 * area if area >= 3 else 9 * area)
            cells += area
        if trace:
            cells += area
    return cells


def _batches(programs, grids, trace):
    batch = []
    work = 0
    for program in programs:
        next_work = _work_bound(program, grids, trace)
        if batch and (len(batch) == 12 or work + next_work > 10_000):
            yield tuple(batch)
            batch = []
            work = 0
        batch.append(program)
        work += next_work
    if batch:
        yield tuple(batch)


class V3Arena:
    """Validate grids, deduplicate expanded tuples and account only worker-reported work."""

    def __init__(self):
        self._transport = _V3Transport()
        self._lock = RLock()
        self._tickets = self._grids = self._executions = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            self._transport.close()

    def attestation(self) -> WorkerAttestation:
        return self._transport.verified

    def counters(self) -> WorkCounters:
        with self._lock:
            return WorkCounters(self._tickets, self._grids, self._executions,
                                self._transport.requests, 1000 * self._transport.max_seconds)

    def _execute_batch(self, programs, grids, *, trace=False):
        programs = tuple(map(validate_program, programs))
        grids = tuple(map(validate_grid, grids))
        if not 1 <= len(grids) <= 24 or not programs:
            raise ValueError("expected programs and 1..24 grids")
        distinct = tuple(dict.fromkeys(programs))
        outputs, noops = {}, []
        total_tickets = total_grids = 0
        with self._lock:
            for batch in _batches(distinct, grids, trace):
                try:
                    rows, flags, tickets, grid_count, calls = self._transport.request([
                        "trajectories" if trace else "evaluate", batch, grids,
                    ])
                    if (len(rows) != len(batch) or len(flags) != len(batch)
                            or any(type(flag) is not bool for flag in flags)
                            or any(type(n) is not int for n in (tickets, grid_count, calls))
                            or tickets != sum(map(len, batch)) or grid_count != len(batch) * len(grids)
                            or calls != tickets * len(grids)):
                        raise RuntimeError("V3 AppContainer returned inconsistent work counters")
                    for program, row in zip(batch, rows):
                        if len(row) != len(grids):
                            raise RuntimeError("V3 AppContainer returned the wrong output count")
                        if trace:
                            if any(len(trail) != len(program) for trail in row):
                                raise RuntimeError("V3 AppContainer returned the wrong trajectory length")
                            outputs[program] = tuple(tuple(map(validate_grid, trail)) for trail in row)
                        else:
                            outputs[program] = tuple(map(validate_grid, row))
                except BaseException:
                    self._transport.close()
                    raise
                self._tickets += tickets
                self._grids += grid_count
                self._executions += calls
                total_tickets += tickets
                total_grids += grid_count
                noops.extend(program for program, flag in zip(batch, flags) if flag)
        return EvalBatch(tuple(outputs[p] for p in programs), total_tickets, total_grids, tuple(noops))

    def evaluate(self, programs, grids, *, policy=False) -> EvalBatch:
        return self._execute_batch(programs, grids)

    def trajectories(self, programs, grids):
        return self._execute_batch(programs, grids, trace=True).outputs

    def fingerprints(self, programs, grids) -> tuple[str, ...]:
        grids = tuple(map(validate_grid, grids))
        programs = tuple(programs)
        if not programs:
            return ()
        outputs = self.evaluate(programs, grids).outputs
        context = sha256(json.dumps(grids, separators=(",", ":")).encode("ascii")).digest()
        return tuple(sha256(context + json.dumps(row, separators=(",", ":")).encode("ascii")).hexdigest()
                     for row in outputs)

# BEGIN V3 APPCONTAINER
def _v3_audit_probe():
    operations = (
        lambda: open("forbidden.txt"), lambda: socket.socket(),
        lambda: subprocess.Popen(["cmd.exe"]), lambda: compile("1", "<forbidden>", "eval"),
    )
    denials = []
    for event, operation in zip(V3_AUDIT_EVENTS, operations):
        try:
            operation()
        except PermissionError as error:
            if str(error) == "worker runtime capability denied: " + event:
                denials.append(event)
    return denials


def _v3_evaluate(programs, grids, trace):
    programs = tuple(map(validate_program, programs))
    grids = tuple(map(validate_grid, grids))
    if not 1 <= len(programs) <= 12 or len(set(programs)) != len(programs) or not 1 <= len(grids) <= 24:
        raise ValueError("invalid V3 batch dimensions or duplicate expanded program")
    rows, flags = [], []
    tickets = calls = grid_count = 0
    for program in programs:
        row, noop = [], False
        program_steps = None
        for grid in grids:
            output, bounded, executed = _execute(program, grid, trace=trace)
            if program_steps is not None and program_steps != executed:
                raise RuntimeError("inconsistent expanded primitive execution")
            program_steps = executed
            calls += executed
            grid_count += 1
            row.append(output)
            noop |= bounded
        tickets += program_steps
        rows.append(row)
        flags.append(noop)
    return rows, flags, tickets, grid_count, calls


def _v3_serve(marker, port):
    global _CONTAINED
    attestation = _verify_appcontainer(marker, port)
    sys.addaudithook(_deny_runtime_capabilities)
    _CONTAINED = True

    def send(packet):
        wire = json.dumps(packet, separators=(",", ":")).encode("ascii") + b"\n"
        if len(wire) > V3_WIRE_LIMIT:
            raise ValueError("V3 reply exceeds its wire bound")
        sys.stdout.buffer.write(wire)
        sys.stdout.buffer.flush()

    send(["ready", *attestation])
    while line := sys.stdin.buffer.readline(V3_WIRE_LIMIT + 1):
        if len(line) > V3_WIRE_LIMIT:
            return
        try:
            command, *arguments = json.loads(line)
            if command == "audit" and not arguments:
                payload = _v3_audit_probe()
            elif command in ("evaluate", "trajectories") and len(arguments) == 2:
                payload = _v3_evaluate(*arguments, trace=command == "trajectories")
            else:
                raise ValueError("unsupported V3 operation")
            send([True, payload])
        except Exception as error:
            send([False, str(error)])
            return
