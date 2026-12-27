# SPDX-License-Identifier: AGPL-3.0-only
"""Small fixtures several test modules share: a converted model written to a folder, a mesh of
real ShardNodes on loopback gRPC around it, and stand-in tokenizers."""
import json
import os
from dataclasses import asdict
from types import SimpleNamespace

from brahma._native import HashRing


def _model_dir(tmp, a, dense, experts):
    from brahma import weights
    os.makedirs(tmp / "experts")
    weights.write_dense(str(tmp / "dense.safetensors"), dense)
    for eid, w in experts.items():
        weights.write_expert(str(tmp / "experts" / f"{eid}.safetensors"), w)
    (tmp / "arch.json").write_text(json.dumps(asdict(a)))
    return str(tmp)


async def _mesh(tmp, model_dir, n=2):
    """`n` nodes of one model on loopback gRPC, each in the others' view and on one hash ring."""
    import grpc

    from brahma.config import NodeConfig
    from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
    from brahma.hfengine import RealSpec
    from brahma.node import ShardNode
    nodes, servers = [], []
    for i in range(1, n + 1):
        server = grpc.aio.server()
        port = server.add_insecure_port("127.0.0.1:0")
        cfg = NodeConfig(node_id=i, port=port, emulate=False, data_dir=str(tmp / "data"), profile_disk_mb=1)
        node = ShardNode(cfg, RealSpec(model_dir))
        pb_grpc.add_ClusterMeshServiceServicer_to_server(node, server)
        await server.start()
        nodes.append(node)
        servers.append(server)
    members = {nd.node_id: {**nd.members[nd.node_id]} for nd in nodes}
    for nd in nodes:
        nd.members = dict(members)
        nd.ring = HashRing({i: 1.0 for i in members})
    return nodes, servers


class _Tok:
    eos_token_id = -1

    def __call__(self, prompt):
        return SimpleNamespace(input_ids=[3, 7, 11, 2])

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(map(str, ids))


class _ChatTok:
    """Character tokenizer with a chat template (ids 3..49 fit the tiny model's vocabulary)."""
    eos_token_id = 0
    all_special_ids = [0]

    def ids(self, text):
        return [3 + ord(c) % 47 for c in text]

    def __call__(self, text, add_special_tokens=True):
        return type("E", (), {"input_ids": self.ids(text)})()

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, continue_final_message=False):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
        return self.ids(text + ("<assistant>" if add_generation_prompt else ""))

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(map(str, ids))


INSTRUCTIONS = "You answer questions about the Brahma mesh, briefly and only from the notes. "
KNOWLEDGE = ("Notes: experts live on shard nodes; the token node runs attention, the router and the LM head; "
             "rows travel as INT4 between boards and FP16 within one.")


def _chat(question, knowledge_in_user=False):
    if knowledge_in_user:                         # media.attach_to_messages puts blocks before the question
        block = f'The user attached 1 file.\n\n<attachment name="notes.txt" kind="text">\n{KNOWLEDGE}\n</attachment>'
        return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": f"{block}\n\n{question}"}]
    return [{"role": "system", "content": INSTRUCTIONS + KNOWLEDGE}, {"role": "user", "content": question}]
