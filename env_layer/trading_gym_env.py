import socket
import struct
import time
import logging
import numpy as np
import gymnasium
from gymnasium import spaces
from typing import Tuple, Dict, Any

class TradingGymnasiumEnv(gymnasium.Env):
    """
    Gymnasium environment that acts as a TCP client to the NautilusServer.
    Runs in a ParallelEnv subprocess.
    """
    def __init__(
        self, 
        agent_id: int, 
        obs_dim: int, 
        host: str = "rl-env", 
        port: int = 5000,
        action_mode: str = "discrete"
    ):
        super().__init__()
        self.agent_id = agent_id
        self.host = host
        self.port = port
        self.obs_dim = obs_dim
        
        self.logger = logging.getLogger(f"TradingGymEnv-{agent_id}")
        self._sock: Optional[socket.socket] = None

        # Define spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        if action_mode == "discrete":
            self.action_space = spaces.Discrete(3)  # 0=flat, 1=long, 2=short
        else:
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(1,), dtype=np.float32
            )

    def _connect(self):
        """Connects to the NautilusServer and identifies the agent."""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        
        connected = False
        for i in range(60):  # Wait up to 30s
            try:
                self._sock.connect((self.host, self.port))
                # Identify immediately: 4 bytes int32
                self._sock.sendall(struct.pack("i", self.agent_id))
                connected = True
                break
            except (ConnectionRefusedError, socket.gaierror):
                time.sleep(0.5)
        
        if not connected:
            raise RuntimeError(f"Agent {self.agent_id} could not connect to {self.host}:{self.port}")

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Sends reset sentinel and waits for the first observation."""
        super().reset(seed=seed)
        
        if self._sock is None:
            self._connect()
        
        # Send reset sentinel: -999.0 as float32
        try:
            self._sock.sendall(struct.pack("f", -999.0))
            obs, _, done, _ = self._recv()
            return obs, {"agent_id": self.agent_id}
        except (ConnectionResetError, BrokenPipeError):
            self._sock = None
            return self.reset(seed=seed, options=options)

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Sends action and waits for reward + next observation."""
        val = float(action) if np.ndim(action) == 0 else float(action[0])
        
        try:
            self._sock.sendall(struct.pack("f", val))
            obs, reward, done, truncated = self._recv()
            return obs, reward, done, truncated, {"agent_id": self.agent_id}
        except (ConnectionResetError, BrokenPipeError):
            self.logger.error("Connection lost in step()")
            # In a real training run, we might want to attempt reconnection or fail the episode
            return np.zeros(self.obs_dim, dtype=np.float32), 0.0, True, False, {"error": "connection_lost"}

    def _recv(self) -> Tuple[np.ndarray, float, bool, bool]:
        """Receives header and payload from server."""
        # Header: reward(f4), obs_len(f4), done(?) = 9 bytes
        header_bytes = self._recvexact(9)
        reward, obs_len, done = struct.unpack("ff?", header_bytes)
        
        # Payload: obs bytes
        obs_bytes = self._recvexact(int(obs_len))
        obs = np.frombuffer(obs_bytes, dtype=np.float32).copy()
        
        return obs, reward, bool(done), False

    def _recvexact(self, n: int) -> bytes:
        """Helper to ensure exactly n bytes are read from the socket."""
        buf = b""
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionResetError("Server closed connection")
            buf += chunk
        return buf

    def close(self):
        if self._sock:
            self._sock.close()
            self._sock = None
