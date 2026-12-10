"""Call Workflomics APE for semantic workflow synthesis over registered executable capabilities."""
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET


_VERSION = "2.6.0"
_IRI = "https://ecodataengine.local/ape#"
_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_OWL = "http://www.w3.org/2002/07/owl#"
_RDFS = "http://www.w3.org/2000/01/rdf-schema#"
_PLAN_TOOL = re.compile(r"(?m)^https://ecodataengine\.local/ape#eco_step_([0-9]+)_([0-9]+)\(Tool([0-9]+)\)$")


class ApePlanningError(ValueError):
    """The APE process failed or returned an invalid workflow."""


def _runtime():
    root = Path(__file__).resolve().parents[3] / "runtime" / "ape"
    java = os.getenv("ECODATA_APE_JAVA") or next(iter(sorted(root.glob("jdk-*/bin/java.exe"))), None)
    java = java or shutil.which("java")
    jar = Path(os.getenv("ECODATA_APE_JAR") or root / f"APE-{_VERSION}-executable.jar")
    if not java or not jar.is_file():
        raise ApePlanningError("APE is unavailable: specify ECODATA_APE_JAVA and ECODATA_APE_JAR or install the portable runtime")
    return str(java), str(jar.resolve()), str(root if root.is_dir() else jar.resolve().parent)


def _ontology(path, goal):
    graph = ET.Element(f"{{{_RDF}}}RDF")
    ET.SubElement(graph, f"{{{_OWL}}}Ontology", {f"{{{_RDF}}}about": _IRI.removesuffix("#")})
    for name, parent in [("Tool", None), ("Conversion", "Tool"), ("EdgeState", None),
                         *((f"State{mask}", "EdgeState") for mask in range(goal + 1))]:
        entry = ET.SubElement(graph, f"{{{_OWL}}}Class", {f"{{{_RDF}}}about": _IRI + name})
        if parent:
            ET.SubElement(entry, f"{{{_RDFS}}}subClassOf", {f"{{{_RDF}}}resource": _IRI + parent})
    ET.ElementTree(graph).write(path, encoding="utf-8", xml_declaration=True)


def _state(mask):
    return {"EdgeState": [f"State{mask}"]}


@lru_cache(maxsize=128)
def _synthesize(java, jar, runtime, count, effects):
    goal = (1 << count) - 1
    with TemporaryDirectory(prefix="ape-edge-", dir=runtime) as directory:
        root = Path(directory)
        _ontology(root / "edge.owl", goal)
        tools = []
        for mask in range(goal):
            for index, (bit, prerequisite) in enumerate(effects):
                if mask & bit or mask & prerequisite != prerequisite:
                    continue
                identifier = f"eco_step_{index}_{mask}"
                tools.append(dict(id=identifier, label=identifier, taxonomyOperations=["Conversion"],
                                  inputs=[_state(mask)], outputs=[_state(mask | bit)]))
        (root / "tools.json").write_text(json.dumps({"functions": tools}), encoding="utf8")
        output = root / "solutions"
        config = dict(ontology_path="edge.owl", ontologyPrefixIRI=_IRI, inputs=[_state(0)], outputs=[_state(goal)],
                      toolsTaxonomyRoot="Tool", dataDimensionsTaxonomyRoots=["EdgeState"],
                      tool_annotations_path="tools.json", strict_tool_annotations="false",
                      solutions_dir_path="solutions", solution_length={"min": count, "max": count + 1},
                      solutions="12", number_of_execution_scripts="0", number_of_cwl_files="0",
                      number_of_generated_graphs="0", use_workflow_input="none",
                      use_all_generated_data="none", timeout_sec="12", debug_mode="false")
        (root / "config.json").write_text(json.dumps(config), encoding="utf8")
        try:
            result = subprocess.run(
                [java, "-Xmx384m", "-Dfile.encoding=UTF-8", "-Dline.separator=\n", "-jar", jar, "synthesis", str(root / "config.json")],
                cwd=directory, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf8",
                errors="replace", timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ApePlanningError(f"APE execution failed: {exc}") from exc
        solutions = output / "solutions.txt"
        if result.returncode or not solutions.is_file():
            detail = (result.stderr + "\n" + result.stdout).strip()[-1600:]
            raise ApePlanningError(f"APE returned no readable workflow: {detail}")
        raw = solutions.read_text(encoding="utf8")
        routes = []
        for solution in raw.split("\n\n"):
            current, state = [], 0
            operations = sorted((int(place), int(action), int(parent))
                                for action, parent, place in _PLAN_TOOL.findall(solution))
            for _, action, parent in operations:
                if action >= len(effects) or parent != state:
                    break
                bit, prerequisite = effects[action]
                if state & bit or state & prerequisite != prerequisite:
                    break
                current.append(action)
                state |= bit
            else:
                if state == goal and tuple(current) not in routes:
                    routes.append(tuple(current))
        return tuple(routes)


def plan_operations(steps, alternatives, *, resource_only=False):
    """Compile atomic effects and their interchangeable operators for APE."""
    groups = list(dict.fromkeys(step.get("effect", step["algorithm"])
                               for items in steps.values() for step in items))
    if not groups and not resource_only:
        return ()
    if not groups:
        groups = ["confirm_resource_port"]
    if len(groups) > 7:
        raise ApePlanningError("APE search depth limit: at most seven independent effects per edge")
    indices = {name: index for index, name in enumerate(groups)}
    prerequisites = [0] * len(groups)
    operators = [{position: [step for step in items if step.get("effect", step["algorithm"]) == name]
                  for position, items in steps.items()} for name in groups]
    for items in steps.values():
        for previous, following in zip(items, items[1:]):
            first = previous.get("effect", previous["algorithm"])
            second = following.get("effect", following["algorithm"])
            if first != second and "bridge.select_time" not in (first, second):
                prerequisites[indices[second]] |= 1 << indices[first]
    effects = [(1 << index, required) for index, required in enumerate(prerequisites)]
    for effect, choices in alternatives.items():
        if effect not in indices:
            continue
        index = indices[effect]
        for choice in choices:
            operators.append({**operators[index], **choice})
            effects.append(effects[index])

    routes = _synthesize(*_runtime(), len(groups), tuple(effects))
    plans = []
    for route in routes:
        plan = {}
        for action in route:
            for position, actions in operators[action].items():
                if actions:
                    plan.setdefault(position, []).extend(actions)
        if plan not in plans:
            plans.append(plan)
    return tuple(plans)
