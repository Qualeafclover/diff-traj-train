import getpass
import re
import subprocess


class NoSuitableNodeError(Exception):
    pass


class NodeInfo:
    def __init__(self, info_str: str):
        node = re.search(r"^NodeName=(\S+)", info_str, re.MULTILINE)
        state = re.search(r"State=([^\s]+)", info_str)
        gpu_total = re.search(r"CfgTRES=.*?gres/gpu=(\d+)", info_str)
        cpu_total = re.search(r"CfgTRES=.*?cpu=(\d+)", info_str)

        assert node, "NodeName not found in scontrol output"
        assert state, "State not found in scontrol output"
        assert gpu_total, "GPU total not found in scontrol output"
        assert cpu_total, "CPU total not found in scontrol output"

        self.node = node.group(1)
        self.state = state.group(1).split("+")
        self.gpu_total = int(gpu_total.group(1))
        self.cpu_total = int(cpu_total.group(1))

        match = re.search(r"AllocTRES=.*?gres/gpu=(\d+)", info_str)
        self.gpu_alloc = int(match.group(1)) if match else 0

        match = re.search(r"AllocTRES=.*?cpu=(\d+)", info_str)
        self.cpu_alloc = int(match.group(1)) if match else 0

        match = re.search(r"Partitions=([^\s]+)", info_str)
        if match:
            self.partition = next(
                (p for p in match.group(1).split(",") if "interactive" not in p),
                None
            )


def filter_node(
    node_info: NodeInfo,
    gpu_req: int,
    cpu_req: int,
    filter_states=("ALLOCATED", "DOWN", "DRAIN", "NOT_RESPONDING", "PLANNED"),
    filter_nodes=("node21",),
):
    if any(state in node_info.state for state in filter_states):
        return None
    elif node_info.node in filter_nodes:
        return None
    elif node_info.gpu_total - node_info.gpu_alloc < gpu_req:
        return None
    elif node_info.cpu_total - node_info.cpu_alloc < cpu_req:
        return None
    else:
        return node_info


def suggest_sbatch(
    node_infos: list[NodeInfo],
    gpu_req: int,
    prefer_nodes: list,
    avoid_nodes: list
):
    prefer, neutral, avoid = [], [], []
    for node_info in node_infos:
        if node_info.node in prefer_nodes:
            prefer.append(node_info)
        elif node_info.node in avoid_nodes:
            avoid.append(node_info)
        else:
            neutral.append(node_info)
    for node in prefer + neutral + avoid:
        nodelist = node.node
        partition = node.partition
        cpu_per_task = min(node.cpu_total // node.gpu_total, (node.cpu_total - node.cpu_alloc) // gpu_req)
        break
    else:
        raise NoSuitableNodeError("No suitable node found.")

    return f"""#!/bin/bash
#SBATCH --account=cluster_users
#SBATCH --partition={partition}
#SBATCH --nodelist={nodelist}
#SBATCH --ntasks-per-node={gpu_req}
#SBATCH --gres=gpu:{gpu_req}
#SBATCH --cpus-per-task={cpu_per_task}"""


def generate_sbatch(
    gpu_req: int,
    cpu_per_gpu: int,
    prefer_nodes: list[str] = ["node04", "node06", "node23"],
    avoid_nodes: list[str] = ["node61", "node02"],
):
    result = subprocess.run(
        ["sinfo", "-N"],
        capture_output=True,
        text=True,
        check=True,
    )

    nodes = set()
    lines = result.stdout.splitlines()
    for line in lines[1:]:
        nodes.add(line.split()[0])

    node_infos = []
    for node in sorted(nodes):
        result = subprocess.run(
            ["scontrol", "show", "node", node],
            capture_output=True,
            text=True,
        )
        node_info = NodeInfo(result.stdout)
        node_infos.append(node_info)

    node_infos = list(
        filter(lambda node_info: filter_node(
            node_info,
            gpu_req=gpu_req,
            cpu_req=cpu_per_gpu * gpu_req
        ), node_infos)
    )

    return suggest_sbatch(
        node_infos,
        gpu_req=gpu_req,
        prefer_nodes=prefer_nodes,
        avoid_nodes=avoid_nodes
    )


def get_job_ids():
    result = subprocess.run(
        ["squeue", "-u", getpass.getuser()],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = result.stdout.splitlines()
    job_ids = [int(line.split()[0]) for line in lines[1:]]
    return job_ids


def get_job_state(job_id: int):
    result = subprocess.run(
        ["squeue", "-j", str(job_id), "-h", "-o", "%T"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


if __name__ == "__main__":

    job_ids = get_job_ids()
    print(f"Current job IDs for user 'shin': [{' '.join((str(job_id) for job_id in job_ids))}]")
    print("Current job states:")
    for job_id in job_ids:
        print(f"  Job {job_id}: {get_job_state(job_id)}")

    result = subprocess.run(
        ["sinfo", "-N"],
        capture_output=True,
        text=True,
        check=True,
    )

    nodes = set()
    lines = result.stdout.splitlines()
    for line in lines[1:]:
        nodes.add(line.split()[0])

    node_infos = []
    for node in sorted(nodes):
        result = subprocess.run(
            ["scontrol", "show", "node", node],
            capture_output=True,
            text=True,
        )
        node_info = NodeInfo(result.stdout)
        node_infos.append(node_info)

    filtered_node_infos = list(
        filter(lambda node_info: filter_node(node_info, gpu_req=1, cpu_req=1), node_infos)
    )

    for node_info in filtered_node_infos or node_infos:
        print(f"Node: {node_info.node}")
        print(f"  State: {', '.join(node_info.state)}")
        print(f"  Partition: {node_info.partition}")
        print(f"  Available GPUs: {node_info.gpu_total - node_info.gpu_alloc}/{node_info.gpu_total}")
        print(f"  Available CPUs: {node_info.cpu_total - node_info.cpu_alloc}/{node_info.cpu_total}")
        print()

    try:
        generated_sbatch = generate_sbatch(gpu_req=1, cpu_per_gpu=1)
    except NoSuitableNodeError as e:
        print(f"Error: {e}")
    else:
        print("Suggested SBATCH script:")
        print(generated_sbatch)
