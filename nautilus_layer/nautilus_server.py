import asyncio
import struct
import logging
import numpy as np
from typing import Dict, Optional

class AgentConnection:
    """
    Manages a single agent's state and communication within the main process.
    Acts as the bridge between a NautilusActor and a TCP client (Gym subprocess).
    """
    def __init__(self, agent_id: int, actor):
        self.agent_id = agent_id
        self.actor = actor
        self._obs_ready = asyncio.Event()
        self._pending_obs: Optional[np.ndarray] = None
        self._pending_reward: float = 0.0
        self._pending_done: bool = False
        self.logger = logging.getLogger(f"AgentConnection-{agent_id}")

    def push_obs(self, obs: np.ndarray, reward: float, done: bool) -> None:
        """
        Called from NautilusActor (main process thread) to deliver new data.
        Uses call_soon_threadsafe if called from a different thread, 
        but usually called from the same event loop in this architecture.
        """
        self._pending_obs = obs
        self._pending_reward = reward
        self._pending_done = done
        self._obs_ready.set()

    async def handle_loop(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """
        The main interaction loop for a connected Gym subprocess.
        """
        try:
            while True:
                # 1. Receive action from subprocess (4 bytes float32)
                action_bytes = await reader.readexactly(4)
                action = struct.unpack("f", action_bytes)[0]

                if action == -999.0:  # Reset sentinel
                    self.logger.info(f"Received reset sentinel for agent {self.agent_id}")
                    # Notify actor to reset its internal state if needed
                    # Note: actor reset is usually driven by the engine, 
                    # but we can trigger specific logic here.
                    if hasattr(self.actor, 'on_episode_reset'):
                        self.actor.on_episode_reset()
                else:
                    # Submit order to NautilusTrader (non-blocking)
                    self.actor.submit_order(action)

                # 2. Wait for NautilusTrader to deliver next obs + reward via push_obs()
                # Default timeout from config (65s for 1-min bars)
                try:
                    await asyncio.wait_for(self._obs_ready.wait(), timeout=70.0)
                except asyncio.TimeoutError:
                    self.logger.error(f"Timeout waiting for observation for agent {self.agent_id}")
                    break
                
                self._obs_ready.clear()

                # 3. Send header (reward:f4, obs_len:f4, done:bool) + obs bytes
                if self._pending_obs is None:
                    self.logger.error(f"Pending obs is None for agent {self.agent_id}")
                    break

                obs_bytes = self._pending_obs.astype(np.float32).tobytes()
                header = struct.pack("ff?",
                    self._pending_reward,
                    float(len(obs_bytes)),
                    self._pending_done)
                
                writer.write(header + obs_bytes)
                await writer.drain()

        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            self.logger.info(f"Subprocess disconnected for agent {self.agent_id}")
        except Exception as e:
            self.logger.error(f"Error handling agent {self.agent_id}: {e}")
        finally:
            writer.close()
            await writer.wait_closed()

class NautilusServer:
    """
    Asyncio TCP server that multiplexes connections from 1500 (or 4) agent subprocesses.
    """
    def __init__(self, agents: list, host: str = "0.0.0.0", port: int = 5000):
        self.host = host
        self.port = port
        # Map agent_id -> AgentConnection
        self.connections: Dict[int, AgentConnection] = {
            a.agent_id: AgentConnection(a.agent_id, a) for a in agents
        }
        # Inject connection handle into actors so they can call push_obs
        for a in agents:
            a._conn = self.connections[a.agent_id]
        
        self.logger = logging.getLogger("NautilusServer")

    async def _client_handler(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """
        Initial handler that identifies the agent before starting the loop.
        """
        try:
            # First 4 bytes identify the agent_id (int32)
            id_bytes = await reader.readexactly(4)
            agent_id = struct.unpack("i", id_bytes)[0]

            if agent_id not in self.connections:
                self.logger.error(f"Unknown agent_id {agent_id} tried to connect.")
                writer.close()
                await writer.wait_closed()
                return

            self.logger.info(f"Agent {agent_id} connected successfully.")
            await self.connections[agent_id].handle_loop(reader, writer)

        except Exception as e:
            self.logger.error(f"Error in client identification: {e}")
            writer.close()
            await writer.wait_closed()

    async def run(self):
        server = await asyncio.start_server(self._client_handler, self.host, self.port)
        addr = server.sockets[0].getsockname()
        self.logger.info(f"NautilusServer listening on {addr}")

        async with server:
            await server.serve_forever()

async def start_nautilus_server(agents: list, host: str = "0.0.0.0", port: int = 5000):
    server = NautilusServer(agents, host, port)
    await server.run()
