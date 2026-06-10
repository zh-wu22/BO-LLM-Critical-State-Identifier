"""
Cognitive Agent Module - LLM-based Domain Expert

This module implements the cognitive agent that acts as a virtual power system expert,
providing strategic guidance for the Bayesian optimization process.

Key Components:
- Knowledge Base: Structured domain knowledge (Knowledge Graph)
- LLM Interface: Integration with large language models
- Prompt Engineering: Chain-of-thought prompting
- Hypothesis Generation: Converting strategic goals to structured priors
"""

import json
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from kb_data_118 import KBData
import os
#import requests
from huggingface_hub import InferenceClient
from models import (
    Load,
    StrategicGoal,
    CognitiveHypothesis,
    PowerGridState,
    Bus,
    Generator,
    TransmissionLine,
)
from config import CognitiveAgentConfig, SystemConfig
from openai import OpenAI

# Load model directly
from transformers import AutoModelForCausalLM

class KnowledgeBase:
    """
    Knowledge Base for power system domain knowledge.
    
    Stores structured information as a knowledge graph:
    - Entities: Components, regions, concepts
    - Relations: Physical connections, influences, causality
    
    In production, this would use Neo4j or similar graph database.
    For this implementation, we use a simplified JSON-based structure.
    """
    
    def __init__(self, kb_path: str):
        """
        Initialize knowledge base.
        
        Args:
            kb_path: Path to knowledge base file
        """
        self.kb_path = kb_path
        self.entities = {}
        self.relations = []
        
        self.initialize_default_kb()
    
    def initialize_default_kb(self) -> None:

        # KBData is a class whose `kb_data` method populates instance attributes.
        # Instantiate and call the initializer method, then read attributes.
        try:
            kb_wrapper = KBData()
            if hasattr(kb_wrapper, 'kb_data') and callable(getattr(kb_wrapper, 'kb_data')):
                kb_wrapper.kb_data()

            self.entities = getattr(kb_wrapper, 'entities', {}) or {}
            self.relations = getattr(kb_wrapper, 'relations', []) or []
        except Exception:
            # Fallback to empty KB to avoid crashing initialization
            print("Warning: Failed to initialize default KB from KBData; using empty KB.")
            self.entities = {}
            self.relations = []


    def load_from_file(self, filepath: str) -> None:
        """Load knowledge base from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.entities = data.get('entities', {})
            self.relations = data.get('relations', [])
    
    def save_to_file(self, filepath: str) -> None:
        """Save knowledge base to JSON file"""
        with open(filepath, 'w') as f:
            json.dump({
                'entities': self.entities,
                'relations': self.relations
            }, f, indent=2)
    
    def query(self, query_type: str, params: Dict[str, Any]) -> Any:
        """
        Enhanced query interface for knowledge base with RAG support.
        
        Supported query types:
        - get_bus_info, get_generator_info, get_line_info, get_transformer_info
        - get_area_info, get_control_concept, get_parameter_relationship
        - get_extreme_scenario, get_operational_pattern
        - search_by_tags, search_by_importance
        - find_related, get_sensitivity_info
        - get_compact_summary (for RAG context injection)
        
        Args:
            query_type: Type of query
            params: Query parameters (entity_id, tags, importance_threshold, etc.)
            
        Returns:
            Query results (dict, list, or None)
        """
        # ===== ENTITY QUERIES =====
        if query_type == "get_bus_info":
            bus_key = params.get("bus_id")
            if isinstance(bus_key, int):
                bus_key = f"bus_{bus_key}"
            return self.entities.get("buses", {}).get(bus_key, {})
        
        elif query_type == "get_generator_info":
            gen_key = params.get("gen_id")
            if isinstance(gen_key, int):
                gen_key = f"gen_{gen_key}"
            return self.entities.get("generators", {}).get(gen_key, {})
        
        elif query_type == "get_line_info":
            line_key = params.get("line_id")
            return self.entities.get("transmission_lines", {}).get(line_key, {})
        
        elif query_type == "get_transformer_info":
            trafo_key = params.get("trafo_id")
            return self.entities.get("transformers", {}).get(trafo_key, {})
        
        elif query_type == "get_area_info":
            area_key = params.get("area_id")
            if isinstance(area_key, int):
                area_key = f"area_{area_key}"
            return self.entities.get("areas", {}).get(area_key, {})
        
        elif query_type == "get_control_concept":
            concept = params.get("concept")
            return self.entities.get("control_concepts", {}).get(concept, {})
        
        elif query_type == "get_parameter_relationship":
            relationship = params.get("relationship")
            return self.entities.get("parameter_relationships", {}).get(relationship, {})
        
        elif query_type == "get_extreme_scenario":
            scenario = params.get("scenario")
            return self.entities.get("extreme_scenarios", {}).get(scenario, {})
        
        elif query_type == "get_operational_pattern":
            pattern = params.get("pattern")
            return self.entities.get("operational_patterns", {}).get(pattern, {})
        
        # ===== SEARCH QUERIES (RAG-optimized) =====
        elif query_type == "search_by_tags":
            tags = params.get("tags", [])
            max_results = params.get("max_results", 10)
            return self._search_by_tags(tags, max_results)
        
        elif query_type == "search_by_importance":
            threshold = params.get("threshold", 0.8)
            categories = params.get("categories", None)  # e.g., ["buses", "generators"]
            return self._search_by_importance(threshold, categories)
        
        elif query_type == "get_compact_summary":
            # Returns compact summaries for RAG context (token-efficient)
            categories = params.get("categories", ["system_overview", "areas", "extreme_scenarios"])
            max_tokens = params.get("max_tokens", 500)
            return self._get_compact_summary(categories, max_tokens)
        
        elif query_type == "get_state_info":
            # Returns compact summaries for RAG context (token-efficient)
            categories = params.get("categories", ["system_overview", "areas"])
            max_tokens = params.get("max_tokens", 500)

            bus_key = params.get("bus_id")
            if isinstance(bus_key, int):
                bus_key = f"bus_{bus_key}"

            gen_key = params.get("gen_id")
            if isinstance(gen_key, int):
                gen_key = f"gen_{gen_key}"

            line_key = params.get("line_id")

            summary = self._get_compact_summary_2(categories, max_tokens)
            summary.append(self.entities.get("buses", {}))
            summary.append(self.entities.get("generators", {}))
            summary.append(self.entities.get("transmission_lines", {}))

            return summary
            
        
        # ===== RELATIONSHIP QUERIES =====
        elif query_type == "find_related":
            entity = params.get("entity")
            relation = params.get("relation", None)  # If None, return all relations
            results = []
            for rel in self.relations:
                if rel["from"] == entity:
                    if relation is None or rel["relation"] == relation:
                        results.append(rel)
            return results
        
        elif query_type == "get_sensitivity_info":
            # Get all sensitivity relationships for parameter tuning
            from_param = params.get("from_param", None)
            to_param = params.get("to_param", None)
            sensitivities = []
            for rel in self.relations:
                if "sensitivity" in rel or "ptdf" in rel.get("mechanism", "") or "lodf" in rel.get("via", ""):
                    if from_param and rel["from"] != from_param:
                        continue
                    if to_param and rel["to"] != to_param:
                        continue
                    sensitivities.append(rel)
            return sensitivities
        
        # ===== TUNING GUIDANCE QUERIES =====
        elif query_type == "get_tuning_guidance":
            # Get tuning guidance for a specific scenario
            scenario = params.get("scenario")
            scenario_data = self.entities.get("extreme_scenarios", {}).get(scenario, {})
            return scenario_data.get("tuning_guidance", {})
        
        elif query_type == "get_critical_contingencies":
            # Get critical N-1 contingencies for a scenario
            scenario = params.get("scenario", None)
            if scenario:
                scenario_data = self.entities.get("extreme_scenarios", {}).get(scenario, {})
                return scenario_data.get("critical_contingencies", [])
            else:
                # Return all critical contingencies across scenarios
                all_contingencies = []
                for scenario_name, scenario_data in self.entities.get("extreme_scenarios", {}).items():
                    contingencies = scenario_data.get("critical_contingencies", [])
                    for cont in contingencies:
                        cont["scenario"] = scenario_name
                        all_contingencies.append(cont)
                return all_contingencies
        
        return None
    
    def _search_by_tags(self, tags: List[str], max_results: int = 10) -> List[Dict[str, Any]]:
        """Search entities by tags (for RAG retrieval)"""
        results = []
        tags_set = set(tag.lower() for tag in tags)
        
        for category, entities in self.entities.items():
            if isinstance(entities, dict) and category != "rag_metadata":
                for entity_key, entity_data in entities.items():
                    if isinstance(entity_data, dict):
                        entity_tags = entity_data.get("tags", [])
                        entity_tags_set = set(tag.lower() for tag in entity_tags)
                        
                        # Compute overlap score
                        overlap = len(tags_set.intersection(entity_tags_set))
                        if overlap > 0:
                            results.append({
                                "category": category,
                                "key": entity_key,
                                "data": entity_data,
                                "overlap_score": overlap,
                                "importance": entity_data.get("importance", 0.5)
                            })
        
        # Sort by overlap score, then importance
        results.sort(key=lambda x: (x["overlap_score"], x["importance"]), reverse=True)
        return results[:max_results]
    
    def _search_by_importance(self, threshold: float, categories: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Search entities by importance threshold"""
        results = []
        
        for category, entities in self.entities.items():
            if categories and category not in categories:
                continue
            if isinstance(entities, dict) and category != "rag_metadata":
                for entity_key, entity_data in entities.items():
                    if isinstance(entity_data, dict):
                        importance = entity_data.get("importance", 0.0)
                        if importance >= threshold:
                            results.append({
                                "category": category,
                                "key": entity_key,
                                "data": entity_data,
                                "importance": importance
                            })
        
        # Sort by importance descending
        results.sort(key=lambda x: x["importance"], reverse=True)
        return results
    
    def _get_compact_summary(self, categories: List[str], max_tokens: int = 500) -> str:
        """Generate compact summary for RAG context (token-efficient)"""
        summary_parts = []
        approx_tokens = 0
        
        for category in categories:
            category_data = self.entities.get(category, {})
            
            if category == "system_overview":
                summary = category_data
                summary_parts.append(f"System: {summary}")
                #approx_tokens += len(summary.split()) + 2
            
            elif category == "areas":
                for area_key, area_data in category_data.items():
                    summary = area_data
                    summary_parts.append(f"{area_key}: {summary}")
                    #approx_tokens += len(summary.split()) + 3
            
            elif category == "extreme_scenarios":
                for scenario_key, scenario_data in category_data.items():
                    summary = scenario_data
                    summary_parts.append(f"{scenario_key}: {summary}")
                    #approx_tokens += len(summary.split()) + 3
                    

            
            elif isinstance(category_data, dict):
                # Generic handling: extract summaries from top-importance items
                items = [
                    (k, v) for k, v in category_data.items()
                    if isinstance(v, dict) and v.get("importance", 0) >= 0.8
                ]
                items.sort(key=lambda x: x[1].get("importance", 0), reverse=True)
                
                for key, data in items[:5]:  # Top 5 per category
                    summary = data.get("summary", "")
                    if summary:
                        summary_parts.append(f"{key}: {summary}")
                        approx_tokens += len(summary.split()) + 3
                        
                        if approx_tokens > max_tokens:
                            break
            
            if approx_tokens > max_tokens:
                break
        
        return "\n".join(summary_parts)
    

    def _get_compact_summary_2(self, categories: List[str], max_tokens: int = 500) -> str:
        """Generate compact summary for RAG context (token-efficient)"""
        summary_parts = []
        approx_tokens = 0
        
        for category in categories:
            category_data = self.entities.get(category, {})
            
            if category == "system_overview":
                summary = category_data.get("summary", "")
                summary_parts.append(f"System: {summary}")
                approx_tokens += len(summary.split()) + 2
            
            elif category == "areas":
                for area_key, area_data in category_data.items():
                    summary = area_data.get("summary", "")
                    summary_parts.append(f"{area_key}: {summary}")
                    approx_tokens += len(summary.split()) + 3
            
            elif category == "extreme_scenarios":
                for scenario_key, scenario_data in category_data.items():
                    summary = scenario_data.get("summary", "")
                    summary_parts.append(f"{scenario_key}: {summary}")
                    approx_tokens += len(summary.split()) + 3
                    
                    if approx_tokens > max_tokens:
                        break
            
            elif isinstance(category_data, dict):
                # Generic handling: extract summaries from top-importance items
                items = [
                    (k, v) for k, v in category_data.items()
                    if isinstance(v, dict) and v.get("importance", 0) >= 0.8
                ]
                items.sort(key=lambda x: x[1].get("importance", 0), reverse=True)
                
                for key, data in items[:5]:  # Top 5 per category
                    summary = data.get("summary", "")
                    if summary:
                        summary_parts.append(f"{key}: {summary}")
                        approx_tokens += len(summary.split()) + 3
                        
                        if approx_tokens > max_tokens:
                            break
            
            if approx_tokens > max_tokens:
                break
        
        return summary_parts
    
    def update_from_grid_state(self, state: PowerGridState) -> None:
        """
        Update knowledge base with actual grid topology and components.
        
        Args:
            state: Power grid state
        """
        # Extract regions from bus areas
        regions = {}
        for bus in state.buses:
            if bus.area not in regions:
                regions[bus.area] = {
                    "type": "region",
                    "buses": [],
                    "generators": [],
                    "loads": []
                }
            regions[bus.area]["buses"].append(bus.id)
        
        # Add generators to regions
        for gen in state.generators:
            for bus in state.buses:
                if bus.id == gen.bus_id:
                    region = bus.area
                    if region in regions:
                        regions[region]["generators"].append(gen.id)
        
        self.entities["regions"] = regions


class PromptBuilder:
    """
    Builds prompts for LLM interaction using chain-of-thought approach.
    """
    
    @staticmethod
    def build_base_state_generation_prompt(
        kb_context: Dict[str, Any],
        optimization_history: Optional[List[Tuple[np.ndarray, float]]] = None
    ) -> str:
        """
        Build prompt for hypothesis generation.
        
        Args:
            strategic_goal: Strategic exploration goal
            kb_context: Context from knowledge base
            optimization_history: Previous optimization results (optional)
            
        Returns:
            Formatted prompt string
        """
        #{json.dumps(kb_context, indent=2)}
        prompt = f"""You are an expert power system security analyst for the IEEE 39-bus New England test system (39 buses: 1 slack, 9 PV, 29 PQ; bus IDs 0–38).

Task: Produce a single, concrete base operating state (a full numeric operating point) that must: (A) produces a converged AC power-flow under the base case and (B) remains secure for all single-component N-1 contingencies (lines, transformers, generators) listed in the provided KB context or system contingencies. If a full N-1 pass is not feasible, explain minimal corrective actions in the chain_of_thought and produce a revised base_state that does pass.

Compact KB context (You can refer the grid topology, bus and component details, and other relevant information through this website):
https://matpower.org/docs/ref/matpower5.0/case39.html

Key constraints you must satisfy in the produced base_state:
- Generator active powers `P_G` must be within each generator's `[P_min, P_max]`.
- Generator reactive powers `Q_G` must be within `[Q_min, Q_max]` and provide necessary voltage support for PV buses.
- Bus voltages must be within [V_min, V_max] for all buses (use 0.95–1.05 p.u. if not specified in KB).
- Line flows must not exceed `rate_a` ratings in the base case, and for every N-1 contingency simulated the max line loading must remain ≤ 100% and no voltage limit violations occur.
- Preserve (or state adjusted) load levels; prefer small load reductions before aggressive generator redispatch.

Output format (strict JSON only — no extra commentary):
```
{{
    "chain_of_thought": "(detailed reasoning steps you took and any checks),",
    "hypothesis_text": "Short summary of the scenario (one sentence)",
    "generation_pattern": {{ "gen_(bus ids)_(P or Q)": value (in MW or MVar)}},
    "renewable_pattern": {{ "ren_(bus ids)": value (in MW) }},
    "storage_pattern": {{ "stor_(bus ids)": value (in MW) }},
    "voltage_pattern": {{ "volt_(bus ids)": value (in p.u.)}},
    "param_vector": [ /* list of numbers matching model.to_vector order: P_gens, Q_gens, P_loads, Q_loads, renewables, storages, controlled_bus_voltages */ ],
    "param_names": [ /* matching names for each element in param_vector, e.g. "gen_0_P", "gen_0_Q", "load_2_P", ... */ ],
    "validation_expectation": {{
        "expected_pf_converged : true",
        "expected_n1_secure : true",
        "checks_summary": {{
            "base_max_line_loading_frac" : 0.0,
            "worst_contingency_max_loading_frac" :0.0,
            "num_voltage_violations_base" : 0,
            "num_voltage_violations_worst_cont" : 0
        }}
    }},
    "confidence": 0.0-1.0
}}
```
(e.g. "gen_3_P" for active power of generator at bus 3, "load_12_Q" for reactive power of load at bus 12). 

Note : 
1. Each bus number is subtracted by 1 to match the bus IDs in the code (0-38). For example, bus 1 in IEEE39 corresponds to bus ID 0 in the code, so generator at bus 39 would be "gen_38_P" and so does for the loads and other components.
2. The "voltage_pattern" or controlled bus voltages are only for PV and slack buses, and the values should be set to ensure they are within limits and provide necessary support.

Chain of thought guidance (include as `chain_of_thought`):
1) Identify critical corridors/lines and the generators that can be adjusted.
2) Compute conservative generator dispatch: set P_G within moderate utilization (e.g. 30–70% P_max) prioritizing online units closest to the stressed corridor.
3) Prefer small load reductions (0–10%) on non-critical loads over exceeding thermal limits; document any such reductions.
4) Cap renewable outputs if they increase contingency severity; prefer curtailment before violating lines.
5) Set PV bus voltage setpoints near 1.00 p.u. and ensure reactive margins.
6) Simulate base-case AC power flow and then perform N-1 contingency checks (each single line/gen/trafo outage). If failures occur, iteratively apply minimal corrective actions (reduce specific load, redispatch from nearby generators, or curtail renewables) and document them in `chain_of_thought` and `notes`.

Important: Return only the JSON object exactly using the schema above. Numeric values should be realistic and consistent with the KB facts and component ratings provided in the KB context. If some KB facts are missing, state the assumption in `chain_of_thought` and use conservative defaults.

Begin and return the JSON object now."""
        
        return prompt

    @staticmethod
    def build_hypothesis_generation_prompt(
        strategic_goal: StrategicGoal,
        kb_context: Dict[str, Any],
        optimization_history: Optional[List[Tuple[np.ndarray, float]]] = None
    ) -> str:
        """
        Build prompt for hypothesis generation.
        
        Args:
            strategic_goal: Strategic exploration goal
            kb_context: Context from knowledge base
            optimization_history: Previous optimization results (optional)
            
        Returns:
            Formatted prompt string
        """
        
        prompt = f"""You are an expert power system security analyst working with the IEEE 39-bus New England test system (39 buses: 1 slack, 9 PV, 29 PQ; bus IDs 0–38).

**Your Task:** Devise a high-level operational scenario hypothesis to test the IEEE39 grid's security limits based on the strategic goal.

**Strategic Goal:** {strategic_goal.description}

**Objective Type:** {strategic_goal.objective_type}

**Knowledge Base Context:**
{json.dumps(kb_context, indent=2)}

Use the IEEE39 topology when naming components: refer to buses by their numeric bus ID (0-38), branches/lines by their from-to bus IDs (e.g. "line 15-16"), and transformers by their index or HV/LV bus pair. When proposing a contingency, provide the component type (`line`, `trafo`, or `gen`) and the identifier (bus IDs or generator id).

**Your Thought Process (Chain of Thought):**

1. **Deconstruct the Goal:**
    - Which buses/regions (by bus ID or zone) are most relevant for IEEE39?  
    - Which corridors or interfaces (specific lines) could become overloaded?  
    - What electrical mechanisms (thermal limit, voltage/reactive limits) cause the target condition?

2. **Query Your Knowledge:**
    - Use the provided KB context and known operational patterns for IEEE39 to refine likely stress scenarios.

3. **Formulate a Physical Hypothesis:**
    - **Generation Pattern:** Specify generators (by bus id) and their active power and reactive power output in MW unit.
    - **Load Pattern:** Specify load (by bus id) and their consumed nominal in MW unit for active and reactive power.
    - **Network Condition:** Indicate any weak areas, low reactive support, or heavily loaded corridors.
    - **Critical Contingency:** Give one or two concrete N-1 contingencies (e.g. `{{"type": "line", "from": 15, "to": 16}}` or `{{"type": "gen", "id": 3}}`).

4. **Translate to Quantitative Ranges:**
    - Provide ranges for generator outputs, load levels, and renewable outputs in MW unit range [min,max]. Use generator IDs or bus ID lists where helpful.

**Output Format:** Return a single JSON object only (no extra text) with this structure. Use bus IDs (0-38) and component identifiers where applicable:
```json
{{
    "chain_of_thought": "...",
    "hypothesis_text": "...",
    "generation_pattern": {{ "gen_(bus ids)_(P or Q)": [min, max], ... }},
    "load_pattern": {{ "load_(bus ids)_(P or Q)": [min, max], ... }},
    "renewable_pattern": {{ "ren_(bus ids)": [min, max], ... }},
    "storage_pattern": {{ "stor_(bus ids)": [min, max], ... }},
    "bus_pattern": {{ "bus_ids": [min, max], ... }},
    "focus_contingency": {{ "type": "line|trafo|gen", "component": "line 15-16" }},
    "confidence": 0.0-1.0
}}
```
    
(e.g. "gen_3_P" for active power of generator at bus 3, "load_12_Q" for reactive power of load at bus 12). 
Note : Each bus number is subtracted by 1 to match the bus IDs in the code (0-38). For example, bus 1 in IEEE39 corresponds to bus ID 0 in the code, so generator at bus 39 would be "gen_38_P" and so does for the loads and other components.

Begin your analysis and produce only the JSON object as output."""
        
        return prompt
    
    @staticmethod
    def build_hypothesis_generation_prompt_2(
        strategic_goal: StrategicGoal,
        kb_context: Dict[str, Any],
        optimization_history: Optional[List[Tuple[np.ndarray, float]]] = None,
        param_state : Optional[Dict[str, float]] = None
    ) -> str:
        """
        Build prompt for hypothesis generation.
        
        Args:
            strategic_goal: Strategic exploration goal
            kb_context: Context from knowledge base
            optimization_history: Previous optimization results (optional)
            
        Returns:
            Formatted prompt string
        """ # -**Load Pattern:** Specify load (by bus id) and their consumed nominal in MW unit for active and reactive power.
            #Do not change too much from the initial state from the given current grid state, only 
            #You should not make any changes to the load

            # - **Renewable Pattern:** Identify renewable buses and expected output generation in MW unit.
            # - **Storage Pattern:** Identify energy storage buses expected charge/discharge nominal in MW unit.
            # - **Bus Voltage Pattern:** Identify bus voltage magnitude (p.u.).

            # "renewable_pattern": {{ "ren_(bus ids)": [min, max], ... }},
            # "storage_pattern": {{ "stor_(bus ids)": [min, max], ... }},
            # "voltage_pattern": {{ "volt_(bus ids)": [min, max], ... }},

        
        if SystemConfig.grid_line == 'Horizontal':
            Area_1_buses = '[6,5,30,10,11,12,9,31,19,33,32,18,23,22,35,21,34]'
            Corridor_lines_from = '[6,4,12,15,15,20]'
            Corridor_lines_to = '[7,5,13,18,23,21]'
            gen_to_move = '[30,31,33,32,35,34]'
            load_to_move = '[0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]'
            region_from = "1"
            region_to = "2"
        elif SystemConfig.grid_line == 'Vertical':
            Area_1_buses = '[0,1,2,3,4,6,7,8,17,24,29,36,38]'
            Corridor_lines_from = '[5,4,3,16,24]'
            Corridor_lines_to = '[6,5,13,17,25]'
            gen_to_move = '[30,31,32,33,34,35,37]'
            load_to_move = '[0,1,2,3,4,6,7,8,17,24,29,36,38]'
            region_from = "2"
            region_to = "1"
        if SystemConfig.grid_line == 'Horizontal_118':
            Area_1_buses = '[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]'
            Corridor_lines_from = '[22,29,37,46,48,48,63,59,59]'
            Corridor_lines_to = '[23,37,39,68,67,65,64,61,61]'
            gen_to_move = '[30,31,33,32,35,34]'
            load_to_move = '[0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]'
            region_from = "2"
            region_to = "1"


        #(For active power only move generators  with bus id in {gen_to_move}, For reactive power you can move any generators)
        #(Only move active power load with bus id in {load_to_move})



        if strategic_goal.objective_type == "maximize_corridor":
            prompt = f"""You are an expert power system security analyst working with the IEEE 39-bus New England test system (39 buses: 1 slack, 9 PV, 29 PQ; bus IDs 0–38).

**Your Task:** You are searching the power system critical operating state through maximizing the power flow of a group of sensitive transmission lines that serves as a connecting corridor between 2 
generation and load islands/regions in the power grid. The first region being the collection of generators, loads, and other components in buses with bus_id = {Area_1_buses}. While the second region being the rest of the buses in the power system.
Thus the group of transmission lines which serve as a connecting corridor between these 2 regions are these 5 lines -> buses_from = {Corridor_lines_from} buses_to = {Corridor_lines_to} (noted by their respective original bus_id and destinated bus_id).
After that, devise an operational state boundaries as a search space for the bayesian optimization to explore/sample, this is expected to lead to a  critical operating state with high loading on the target corridor lines.

Note : Each bus number mentioned above is already subtracted by 1 (0-38)

**Strategic Goal:** {strategic_goal.description}

**Objective Type:** {strategic_goal.objective_type}

**Knowledge Base Context:**
{json.dumps(kb_context, indent=2)}

You can refer the grid topology, bus and component details, and other relevant information through this website (with bus_id still being the original numbering 1-117):
https://matpower.org/docs/ref/matpower5.0/case39.html

**Curent Power Grid State:** 
{json.dumps(param_state, indent=2)}


(This is Important!)
- increase the transmission power flows from region {region_from} to region {region_to} incrementally to form the new operatonal state boundaries as the output
- Ensure the active power balance of the system demand and supply

Use the IEEE39 topology when naming components: refer to buses by their numeric bus ID (0-38), branches/lines by their from-to bus IDs (e.g. "line 15-16"), and transformers by their index or HV/LV bus pair. When proposing a contingency, provide the component type (`line`, `trafo`, or `gen`) and the identifier (bus IDs or generator id).

**Your Thought Process (Chain of Thought):**

1. **Deconstruct the Goal:**
    - Which buses/regions (by bus ID or zone) are most relevant for IEEE39?  
    - Which corridors or interfaces (specific lines) could become overloaded?  
    - What electrical mechanisms (thermal limit, voltage/reactive limits) cause the target condition?

2. **Query Your Knowledge:**
    - Use the provided KB context and known operational patterns for IEEE39 to refine likely stress scenarios.

3. **Formulate a Physical Hypothesis:**
    - **Generation Pattern:** Specify generators (by bus id) and their active power and reactive power output in MW unit. (For active power only move generators  with bus id in {gen_to_move}, For reactive power you can move any generators)
    - **Load Pattern:** Specify load (by bus id) and their consumed nominal in MW unit for active and reactive power. (Only move active power load with bus id in {load_to_move})
    - **Network Condition:** Indicate any weak areas, low reactive support, or heavily loaded corridors.
    - **Critical Contingency:** Give one or two concrete N-1 contingencies (e.g. `{{"type": "line", "from": 15, "to": 16}}` or `{{"type": "gen", "id": 3}}`).

4. **Translate to Quantitative Ranges:**
    - Provide ranges for generator outputs, load levels in MW unit range [min,max]. Use generator IDs or bus ID lists where helpful.

**Output Format:** Return a single JSON object only (no extra text) with this structure. Use bus IDs (0-38) and component identifiers where applicable:
```json
{{
    "chain_of_thought": "...",
    "hypothesis_text": "...",
    "generation_pattern": {{ "gen_(bus ids)_(P or Q)": [min, max], ... }},
    "load_pattern": {{ "load_(bus ids)_(P or Q)": [min, max], ... }},
    "focus_contingency": {{ "type": "line|trafo|gen", "component": "line 15-16" }},
    "confidence": 0.0-1.0
}}
```
    
(e.g. "gen_3_P" for active power of generator at bus 3, "load_12_Q" for reactive power of load at bus 12). 
Note : Each bus number is subtracted by 1 to match the bus IDs in the code (0-38). For example, bus 1 in IEEE39 corresponds to bus ID 0 in the code, so generator at bus 39 would be "gen_38_P" and so does for the loads and other components.

Begin your analysis and produce only the JSON object as output."""

        if strategic_goal.objective_type == "maximize_corridor_118":
            prompt = f"""You are an expert power system security analyst working with the IEEE 118-bus test system (118 buses: 1 slack, 54 PV, 63 PQ; bus IDs 0–117).

**Your Task:** You are searching the power system critical operating state through maximizing the power flow of a group of sensitive transmission lines that serves as a connecting corridor between 2 
generation and load islands/regions in the power grid. The first region being the collection of generators, loads, and other components in buses with bus_id = {Area_1_buses}. While the second region being the rest of the buses in the power system.
Thus the group of transmission lines which serve as a connecting corridor between these 2 regions are these 8 lines -> buses_from = {Corridor_lines_from} buses_to = {Corridor_lines_to} (noted by their respective original bus_id and destinated bus_id).
After that, devise an operational state boundaries as a search space for the bayesian optimization to explore/sample, this is expected to lead to a  critical operating state with high loading on the target corridor lines.

Note : Each bus number mentioned above has been subtracted by 1 (0-117)

**Strategic Goal:** {strategic_goal.description}

**Objective Type:** {strategic_goal.objective_type}

**Knowledge Base Context:**
{json.dumps(kb_context, indent=2)}

You can refer the grid topology, bus and component details, and other relevant information through this website:
https://matpower.org/docs/ref/matpower5.0/case118.html

**Curent Power Grid State:** 
{json.dumps(param_state, indent=2)}


(This is Important!)
- increase the transmission power flows from region {region_from} to region {region_to} incrementally to form the new operatonal state boundaries as the output
- Ensure the active power balance of the system demand and supply

Use the IEEE39 topology when naming components: refer to buses by their numeric bus ID (0-117), branches/lines by their from-to bus IDs (e.g. "line 15-16"), and transformers by their index or HV/LV bus pair. When proposing a contingency, provide the component type (`line`, `trafo`, or `gen`) and the identifier (bus IDs or generator id).

**Your Thought Process (Chain of Thought):**

1. **Deconstruct the Goal:**
    - Which buses/regions (by bus ID or zone) are most relevant for IEEE118?  
    - Which corridors or interfaces (specific lines) could become overloaded?  
    - What electrical mechanisms (thermal limit, voltage/reactive limits) cause the target condition?

2. **Query Your Knowledge:**
    - Use the provided KB context and known operational patterns for IEEE118 to refine likely stress scenarios.

3. **Formulate a Physical Hypothesis:**
    - **Generation Pattern:** Specify generators (by bus id) and their active power and reactive power output in MW unit. (For active power only move generators in region {region_from}, For reactive power you can move any generators)
    - **Load Pattern:** Specify load (by bus id) and their consumed nominal in MW unit for active and reactive power. (Only move active power load in region {region_to})
    - **Network Condition:** Indicate any weak areas, low reactive support, or heavily loaded corridors.
    - **Critical Contingency:** Give one or two concrete N-1 contingencies (e.g. `{{"type": "line", "from": 15, "to": 16}}` or `{{"type": "gen", "id": 3}}`).

4. **Translate to Quantitative Ranges:**
    - Provide ranges for generator outputs, load levels in MW unit range [min,max]. Use generator IDs or bus ID lists where helpful.

**Output Format:** Return a single JSON object only (no extra text) with this structure. Use bus IDs (0-117) and component identifiers where applicable:
```json
{{
    "chain_of_thought": "...",
    "hypothesis_text": "...",
    "generation_pattern": {{ "gen_(bus ids)_(P or Q)": [min, max], ... }},
    "load_pattern": {{ "load_(bus ids)_(P or Q)": [min, max], ... }},
    "focus_contingency": {{ "type": "line|trafo|gen", "component": "line 15-16" }},
    "confidence": 0.0-1.0
}}
```
    
(e.g. "gen_3_P" for active power of generator at bus 3, "load_12_Q" for reactive power of load at bus 12). 
Note : Each bus number is subtracted by 1 to match the bus IDs in the code (0-117). For example, bus 1 in IEEE118 corresponds to bus ID 0 in the code, so generator at bus 118 would be "gen_117_P" and so does for the loads and other components.

Begin your analysis and produce only the JSON object as output."""
            
        
        elif strategic_goal.objective_type == "maximize_corridor_renewable":
            prompt = f"""You are an expert power system security analyst working with the IEEE 39-bus New England test system (39 buses: 1 slack, 9 PV, 29 PQ; bus IDs 0–38).

**Your Task:** You are searching the power system critical operating state through maximizing the power flow of a group of sensitive transmission lines that serves as a connecting corridor between 2 
generation and load islands/regions in the power grid. The first region being the collection of generators, loads, and other components in buses with bus_id = {Area_1_buses}. While the second region being the rest of the buses in the power system.
Thus the group of transmission lines which serve as a connecting corridor between these 2 regions are these 7 lines -> buses_from = {Corridor_lines_from}, buses_to = {Corridor_lines_to} (noted by their respective original bus_id and destinated bus_id). 
On top of that, we also add a DFIG wind turbine at bus [0,3,7,15,25] with maximum active power output of 100 MW per turbine and constant PF of 0.9, it's uncertainty is modeled using Monte Carlo Simulation + LHS sampling (you don't need to provide an operational state boundary for the output, but you need to consider this uncertainty element when devising other 
equipments operational state boundary).

After that, devise an operational state boundaries as a search space for the bayesian optimization to explore/sample, this is expected to lead to a  critical operating state with high loading on the target corridor lines.

Note : Each bus number mentioned above is already subtracted by 1 (0-38)

**Strategic Goal:** {strategic_goal.description}

**Objective Type:** {strategic_goal.objective_type}

**Knowledge Base Context:**
{json.dumps(kb_context, indent=2)}

**Curent Power Grid State:** 
{json.dumps(param_state, indent=2)}


(This is Important!)
- increase the transmission power flows from region {region_from} to region {region_to} slowly to form the new operatonal state boundaries as the output

Use the IEEE39 topology when naming components: refer to buses by their numeric bus ID (0-38), branches/lines by their from-to bus IDs (e.g. "line 15-16"), and transformers by their index or HV/LV bus pair. When proposing a contingency, provide the component type (`line`, `trafo`, or `gen`) and the identifier (bus IDs or generator id).

**Your Thought Process (Chain of Thought):**

1. **Deconstruct the Goal:**
    - Which buses/regions (by bus ID or zone) are most relevant for IEEE39?  
    - Which corridors or interfaces (specific lines) could become overloaded?  
    - What electrical mechanisms (thermal limit, voltage/reactive limits) cause the target condition?

2. **Query Your Knowledge:**
    - Use the provided KB context and known operational patterns for IEEE39 to refine likely stress scenarios.

3. **Formulate a Physical Hypothesis:**
    - **Generator bounds: P_min to P_max and Q_min to Q_max (p.u., relative to each generator's rated P_max and Q_max) (For active power only move generators  with bus id in {gen_to_move}, For reactive power you can move any generators)
    - **Load bounds: typical 0.8-1.2× nominal load in MW unit (For active power Only move load with bus id in {load_to_move})
    - **Network Condition:** Indicate any weak areas, low reactive support, or heavily loaded corridors.
    - **Critical Contingency:** Give one or two concrete N-1 contingencies (e.g. `{{"type": "line", "from": 15, "to": 16}}` or `{{"type": "gen", "id": 3}}`).

4. **Translate to Quantitative Ranges:**
    - Provide ranges for generator outputs, load levels, and renewable outputs in MW unit range [min,max]. Use generator IDs or bus ID lists where helpful.

**Output Format:** Return a single JSON object only (no extra text) with this structure. Use bus IDs (0-38) and component identifiers where applicable:
```json
{{
    "chain_of_thought": "...",
    "hypothesis_text": "...",
    "generation_pattern": {{ "gen_(bus ids)_(P or Q)": [min, max], ... }},
    "load_pattern": {{ "load_(bus ids)_(P or Q)": [min, max], ... }},
    "focus_contingency": {{ "type": "line|trafo|gen", "component": "line 15-16" }},
    "confidence": 0.0-1.0
}}
```
    
(e.g. "gen_3_P" for active power of generator at bus 3, "load_12_Q" for reactive power of load at bus 12). 
Note : Each bus number is subtracted by 1 to match the bus IDs in the code (0-38). For example, bus 1 in IEEE39 corresponds to bus ID 0 in the code, so generator at bus 39 would be "gen_38_P" and so does for the loads and other components.

Begin your analysis and produce only the JSON object as output."""

        elif strategic_goal.objective_type == "maximize_generation":
            prompt = f"""You are an expert power system security analyst working with the IEEE 39-bus New England test system (39 buses: 1 slack, 9 PV, 29 PQ; bus IDs 0–38).

**Your Task:** You are searching the power system critical operating state through maximizing the generator's active power output in the power grid. 
After that, devise an operational state boundaries as a search space for the bayesian optimization to explore/sample, this is expected to lead to a critical operating state with maximize generator active power output or maximize system load demand.

Note : Each bus number mentioned above is already subtracted by 1 (0-38)

**Strategic Goal:** {strategic_goal.description}

**Objective Type:** {strategic_goal.objective_type}

**Knowledge Base Context:**
{json.dumps(kb_context, indent=2)}

**Curent Power Grid State:** 
{json.dumps(param_state, indent=2)}


(This is Important!)
- increase the transmission power flows from region 1 to region 2 slowly to form the new operatonal state boundaries as the output

Use the IEEE39 topology when naming components: refer to buses by their numeric bus ID (0-38), branches/lines by their from-to bus IDs (e.g. "line 15-16"), and transformers by their index or HV/LV bus pair. When proposing a contingency, provide the component type (`line`, `trafo`, or `gen`) and the identifier (bus IDs or generator id).

**Your Thought Process (Chain of Thought):**

1. **Deconstruct the Goal:**
    - Which buses/regions (by bus ID or zone) are most relevant for IEEE39?  
    - Which lines could become overloaded?  
    - What electrical mechanisms (thermal limit, voltage/reactive limits) cause the target condition?

2. **Query Your Knowledge:**
    - Use the provided KB context and known operational patterns for IEEE39 to maximize generators' active power output while maintaining system static and transient stability.

3. **Formulate a Physical Hypothesis:**
    - **Generation Pattern:** Specify generators (by bus id) and their active power and reactive power output in MW unit.
    - **Load Pattern:** Specify load (by bus id) and their consumed nominal in MW unit for active and reactive power.
    - **Renewable Pattern:** Identify renewable buses and expected output generation in MW unit.
    - **Storage Pattern:** Identify energy storage buses expected charge/discharge nominal in MW unit.
    - **Bus Voltage Pattern:** Identify bus voltage magnitude (p.u.).
    - **Network Condition:** Indicate any weak areas, low reactive support, or heavily loaded corridors.
    - **Critical Contingency:** Give one or two concrete N-1 contingencies (e.g. `{{"type": "line", "from": 15, "to": 16}}` or `{{"type": "gen", "id": 3}}`).

4. **Translate to Quantitative Ranges:**
    - Provide ranges for generator outputs, load levels, and renewable outputs in MW unit range [min,max]. Use generator IDs or bus ID lists where helpful.

**Output Format:** Return a single JSON object only (no extra text) with this structure. Use bus IDs (0-38) and component identifiers where applicable:
```json
{{
    "chain_of_thought": "...",
    "hypothesis_text": "...",
    "generation_pattern": {{ "gen_(bus ids)_(P or Q)": [min, max], ... }},
    "load_pattern": {{ "load_(bus ids)_(P or Q)": [min, max], ... }},
    "renewable_pattern": {{ "ren_(bus ids)": [min, max], ... }},
    "storage_pattern": {{ "stor_(bus ids)": [min, max], ... }},
    "bus_pattern": {{ "bus_ids": [min, max], ... }},
    "focus_contingency": {{ "type": "line|trafo|gen", "component": "line 15-16" }},
    "confidence": 0.0-1.0
}}
```
    
(e.g. "gen_3_P" for active power of generator at bus 3, "load_12_Q" for reactive power of load at bus 12). 
Note : Each bus number is subtracted by 1 to match the bus IDs in the code (0-38). For example, bus 1 in IEEE39 corresponds to bus ID 0 in the code, so generator at bus 39 would be "gen_38_P" and so does for the loads and other components.

Begin your analysis and produce only the JSON object as output."""

        
        return prompt
    

# **Your Task:** You are searching the power system critical operating state through maximizing the power flow of a group of sensitive transmission lines that serves as a connecting corridor between 2 
# generation and load islands/regions in the power grid. To do this, you have to locate the 2 seperated generation + load regions and which transmission lines in the power system that 
# serve as the connecting corridor between these 2 regions. After that, devise an operational state boundaries as a search space for the bayesian optimization to explore/sample, this is expected to lead to a  critical operating state with high loading on the target corridor lines.

# **Strategic Goal:** {strategic_goal.description}

# **Objective Type:** {strategic_goal.objective_type}

# **Knowledge Base Context:**
# {json.dumps(kb_context, indent=2)}

# **Curent Power Grid State:** 
# {json.dumps(param_state, indent=2)}


# (This is Important!)
# - Do not change too much from the initial state from the given current grid state, only increase the transmission power flows from 1 region to the other by a small increment to form the new operatonal state boundaries as the output
# - You should not make any changes to the load

# Use the IEEE39 topology when naming components: refer to buses by their numeric bus ID (0-38), branches/lines by their from-to bus IDs (e.g. "line 15-16"), and transformers by their index or HV/LV bus pair. When proposing a contingency, provide the component type (`line`, `trafo`, or `gen`) and the identifier (bus IDs or generator id).

# **Your Thought Process (Chain of Thought):**

# 1. **Deconstruct the Goal:**
#     - Which buses/regions (by bus ID or zone) are most relevant for IEEE39?  
#     - Which corridors or interfaces (specific lines) could become overloaded?  
#     - What electrical mechanisms (thermal limit, voltage/reactive limits) cause the target condition?

# 2. **Query Your Knowledge:**
#     - Use the provided KB context and known operational patterns for IEEE39 to refine likely stress scenarios.

# 3. **Formulate a Physical Hypothesis:**
#     - **Generation Pattern:** Specify generators (by bus id) and their active power and reactive power output in MW unit.
#     - **Renewable Pattern:** Identify renewable buses and expected output generation in MW unit.
#     - **Storage Pattern:** Identify energy storage buses expected charge/discharge nominal in MW unit.
#     - **Bus Voltage Pattern:** Identify bus voltage magnitude (p.u.).
#     - **Network Condition:** Indicate any weak areas, low reactive support, or heavily loaded corridors.
#     - **Critical Contingency:** Give one or two concrete N-1 contingencies (e.g. `{{"type": "line", "from": 15, "to": 16}}` or `{{"type": "gen", "id": 3}}`).

# 4. **Translate to Quantitative Ranges:**
#     - Provide ranges for generator outputs, load levels, and renewable outputs in MW unit range [min,max]. Use generator IDs or bus ID lists where helpful.

# **Output Format:** Return a single JSON object only (no extra text) with this structure. Use bus IDs (0-38) and component identifiers where applicable:
# ```json
# {{
#     "chain_of_thought": "...",
#     "hypothesis_text": "...",
#     "generation_pattern": {{ "gen_(bus ids)_(P or Q)": [min, max], ... }},
#     "renewable_pattern": {{ "ren_(bus ids)": [min, max], ... }},
#     "storage_pattern": {{ "stor_(bus ids)": [min, max], ... }},
#     "bus_pattern": {{ "bus_ids": [min, max], ... }},
#     "focus_contingency": {{ "type": "line|trafo|gen", "component": "line 15-16" }},
#     "confidence": 0.0-1.0
# }}
# ```
    
# (e.g. "gen_3_P" for active power of generator at bus 3, "load_12_Q" for reactive power of load at bus 12). 
# Note : Each bus number is subtracted by 1 to match the bus IDs in the code (0-38). For example, bus 1 in IEEE39 corresponds to bus ID 0 in the code, so generator at bus 39 would be "gen_38_P" and so does for the loads and other components.

# Begin your analysis and produce only the JSON object as output."""

    @staticmethod
    def build_guidance_update_prompt(
        current_hypothesis: CognitiveHypothesis,
        optimization_history: List[Tuple[np.ndarray, float]],
        best_value: float
    ) -> str:
        """
        Build prompt for updating cognitive guidance during optimization.
        
        Args:
            current_hypothesis: Current hypothesis
            optimization_history: Optimization history
            best_value: Best objective value found so far
            
        Returns:
            Prompt for LLM
        """
        # Analyze recent trends
        recent_samples = optimization_history[-10:] if len(optimization_history) > 10 else optimization_history
        
        prompt = f"""You are monitoring an ongoing Bayesian optimization targeting critical conditions on the IEEE 39-bus system (39 buses: IDs 0–38).

**Current Hypothesis:** {current_hypothesis.hypothesis_text}

**Optimization Progress:**
- Total evaluations: {len(optimization_history)}
- Best objective value found: {best_value:.4f}
- Recent samples: {len(recent_samples)}

When answering, consider IEEE39-specific signals such as: number of contingencies evaluated, frequency of diverged power flows, worst voltage violation magnitude (p.u.), and worst line loading (fraction of thermal limit). If you recommend a contingency to prioritize, identify it by `type` and component ID (e.g. `{{"type":"line","component":"15-16"}}`).

**Your Task:** Analyze the progress and state whether the current search direction should be maintained, adjusted, or intensified. Suggest specific changes to the guidance weight and, if applicable, identify particular bus ranges, generators, or lines to focus on (use bus IDs 0–38).

**Output Format:** Provide a single JSON object with these keys:
```json
{{
    "analysis": "...",
    "recommendation": "maintain|adjust|intensify",
    "adjusted_guidance_weight": 0.0-1.0,
    "recommend_focus": {{ "type": "line|gen|bus", "component": "15-16|3|[12,13,14]" }},
    "reasoning": "..."
}}
```

Return only the JSON object (no additional commentary)."""
        
        return prompt
    
    @staticmethod
    def build_boundary_adjustment_prompt(
        strategic_goal: StrategicGoal,
        current_hypothesis: CognitiveHypothesis,
        optimization_history: List[Tuple[np.ndarray, float]],
        current_bounds: List[Tuple[float, float]],
        param_names: List[str],
        best_value: float
    ) -> str:
        """
        Build prompt for adjusting search space boundaries during optimization.
        
        Args:
            current_hypothesis: Current hypothesis
            optimization_history: Optimization history
            current_bounds: Current parameter bounds
            param_names: Names of parameters
            best_value: Best objective value found so far
            
        Returns:
            Prompt for LLM
        """
        # Analyze exploration patterns
        recent_samples = optimization_history[-20:] if len(optimization_history) > 20 else optimization_history

        # Robustly convert recent sample inputs to a 2-D array.
        # Some optimization backends may append vectors with inconsistent shapes
        # (lists, 1x arrays, or wrong dimensionality). Only use samples that
        # match the expected parameter dimensionality (from current_bounds).
        exploration_stats = []
        expected_dim = len(current_bounds) if current_bounds is not None else (len(param_names) if param_names is not None else None)

        valid_X = []
        for x, _ in recent_samples:
            try:
                arr = np.asarray(x).ravel()
            except Exception:
                continue

            # Accept only samples matching expected dimensionality
            if expected_dim is None or arr.size == expected_dim:
                valid_X.append(arr.astype(float))
            else:
                # skip mismatched samples
                continue

        if len(valid_X) == 0:
            # No valid recent samples — leave exploration_stats empty
            exploration_stats = []
        else:
            X_recent = np.vstack(valid_X)

            for dim in range(X_recent.shape[1]):
                dim_values = X_recent[:, dim]
                lower, upper = current_bounds[dim]
                range_size = upper - lower

                # Check where samples are concentrated
                mean_val = float(np.mean(dim_values))
                std_val = float(np.std(dim_values))
                min_val = float(np.min(dim_values))
                max_val = float(np.max(dim_values))

                # Normalized position in current bounds
                mean_position = (mean_val - lower) / range_size if range_size > 1e-6 else 0.5

                # Edge exploration check (lower/upper 10% of the current bounds)
                n_samples_dim = max(1, X_recent.shape[0])
                at_lower = np.sum(dim_values < lower + 0.1 * range_size) / n_samples_dim
                at_upper = np.sum(dim_values > upper - 0.1 * range_size) / n_samples_dim

                exploration_stats.append({
                    "param": param_names[dim] if dim < len(param_names) else f"param_{dim}",
                    "bounds": [float(lower), float(upper)],
                    "mean": float(mean_val),
                    "std": float(std_val),
                    "min": float(min_val),
                    "max": float(max_val),
                    "mean_position": float(mean_position),
                    "at_lower_edge": float(at_lower),
                    "at_upper_edge": float(at_upper)
                })
        #Do not change too much from the initial state, Slowly increment the power flow from region 1  to region 2 to ensure the new boundaries are close to the current grid state and lead to a critical operating state with high loading on the target corridor lines.
        # - Renewable bounds: 0 to P_max in MW unit
        # - Storage bounds: -P_max (discharge) to P_max (charge) in MW unit
        # - Voltage bounds: 0.9-1.1 p.u. （Slack and PV Bus)
        #  "param_name": "P_gen_3" or "Q_gen_3" or "P_load_1" or "Q_load_1",

        #Horizontal
        # gen: [30,31,33,32,35,34], load [0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]

        #Vertical
        # gen: [30,31,32,33,34,35,37], load [0,1,2,3,4,6,7,8,17,24,29,36,38]
        # You can adjust genrator active/reactive power bounds, load bounds, renewable outputs, storage charge/discharge limits.

        #- Generator bounds: P_min to P_max and Q_min to Q_max (p.u., relative to each generator's rated P_max and Q_max) (For active power only move generators  with bus id in {gen_to_move}, For reactive you can move any generators)
         #- Load bounds: typical 0.8-1.2× nominal load in MW unit (Only move active power load with bus id in {load_to_move})

        if SystemConfig.grid_line == 'Horizontal':
            Area_1_buses = '[6,5,30,10,11,12,9,31,19,33,32,18,23,22,35,21,34]'
            Corridor_lines_from = '[6,4,12,15,15,20]'
            Corridor_lines_to = '[7,5,13,18,23,21]'
            gen_to_move = '[30,31,33,32,35,34]'
            load_to_move = '[0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]'
            region_from = "1"
            region_to = "2"
        elif SystemConfig.grid_line == 'Vertical':
            Area_1_buses = '[0,1,2,3,4,6,7,8,17,24,29,36,38]'
            Corridor_lines_from = '[5,4,3,16,24]'
            Corridor_lines_to = '[6,5,13,17,25]'
            gen_to_move = '[30,31,32,33,34,35,37]'
            load_to_move = '[0,1,2,3,4,6,7,8,17,24,29,36,38]'
            region_from = "2"
            region_to = "1"
        elif SystemConfig.grid_line == 'Horizontal_118':
            Area_1_buses = '[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]'
            Corridor_lines_from = '[22,29,37,46,48,48,63,59,59]'
            Corridor_lines_to = '[23,37,39,68,67,65,64,61,61]'
            region_from = "2"
            region_to = "1"

        if strategic_goal.objective_type == "maximize_corridor":
            prompt = f"""You are analyzing the search space exploration for Bayesian optimization on the IEEE 39-bus system.

**Context:**  You are searching the power system critical operating state through maximizing the power flow of a group of sensitive transmission lines that serves as a connecting corridor between 2 
generation and load islands/regions in the power grid. The first region being the collection of generators, loads, and other components in buses with bus_id = {Area_1_buses}. While the second region being the rest of the buses in the power system.
Thus the group of transmission lines which serve as a connecting corridor between these 2 regions are these 5 lines -> buses_from = {Corridor_lines_from} buses_to = {Corridor_lines_to} (noted by their respective original bus_id and destinated bus_id).
After that, devise an operational state boundaries as a search space for the bayesian optimization to explore/sample, this is expected to lead to a  critical operating state with high loading on the target corridor lines.

(This is Important!)
- increase the transmission power flows from region {region_from} to region {region_to} incrementally to form the new operatonal state boundaries as the output
- Ensure the active power balance of the system demand and supply

**Current Hypothesis:** {current_hypothesis.hypothesis_text}

**Optimization Progress:**
- Total evaluations: {len(optimization_history)}
- Best objective value: {best_value:.4f}
- Recent samples analyzed: {len(recent_samples)}

**Exploration Statistics (per parameter):**
{json.dumps(exploration_stats[:10], indent=2)}


**Your Task:** Analyze the exploration patterns and recommend boundary adjustments to maximize the objective value:

1. **Shrink**: If samples cluster in a subregion, narrow bounds to intensify search
2. **Expand**: If samples hit boundary edges frequently, widen bounds to explore further
3. **Shift**: If optimal region appears offset from center, shift bounds without changing size
4. **Maintain**: If exploration is balanced, keep current bounds

    For IEEE39 (bus IDs 0-38), consider:
    - Generator bounds: P_min to P_max and Q_min to Q_max (p.u., relative to each generator's rated P_max and Q_max) (For active power only move generators  with bus id in {gen_to_move}, For reactive you can move any generators)
    - Load bounds: typical 0.8-1.2× nominal load in MW unit (Only move active power load with bus id in {load_to_move})
    - Renewable bounds: 0 to P_max in MW unit
    - Storage bounds: -P_max (discharge) to P_max (charge) in MW unit
    - Physical feasibility constraints
    - Slowly increment the power flow from region {region_from} to region {region_to} to ensure the new boundaries lead to a critical operating state with high loading on the target corridor lines.
    - Use the provided knowledge base (`kb_data`) as a RAG knowledge base for factual context and component ratings.

**Output Format:** Return a single JSON object:
```json
{{
    "analysis": "Brief analysis of exploration patterns",
    "adjustments": [
        {{
            "param_index": 0,
            "param_name": "P_gen_3" or "Q_gen_3" or "P_load_1" or "Q_load_1",
            "action": "shrink|expand|shift|maintain",
            "new_bounds": [min, max]
            "reasoning": "Why this adjustment"
        }}
    ],
    "overall_recommendation": "shrink_search|expand_search|shift_focus|maintain",
    "confidence": 0.0-1.0
}}
```
Note: 
- You can adjust genrator active/reactive power bounds, load bounds, renewable outputs, storage charge/discharge limits.
- If best objective value is -1000000000, thus it means the grid's voltage violations or transmission lines powerflow or the transient voltage/frequency/rotor angle have exceeded the tolerable save limit of the power system and you have to reduce the lines power flow by trying different combinations of decision variables
Provide adjustments only for parameters that need changes (max 10 most critical). Return only the JSON object."""
            
        if strategic_goal.objective_type == "maximize_corridor_118":
            prompt = f"""You are analyzing the search space exploration for Bayesian optimization on the IEEE 39-bus system.

**Context:**  You are searching the power system critical operating state through maximizing the power flow of a group of sensitive transmission lines that serves as a connecting corridor between 2 
generation and load islands/regions in the power grid. The first region being the collection of generators, loads, and other components in buses with bus_id = {Area_1_buses}. While the second region being the rest of the buses in the power system.
Thus the group of transmission lines which serve as a connecting corridor between these 2 regions are these 9 lines -> buses_from = {Corridor_lines_from} buses_to = {Corridor_lines_to} (noted by their respective original bus_id and destinated bus_id).
After that, devise an operational state boundaries as a search space for the bayesian optimization to explore/sample, this is expected to lead to a  critical operating state with high loading on the target corridor lines.

(This is Important!)
- increase the transmission power flows from region {region_from} to region {region_to} incrementally to form the new operatonal state boundaries as the output
- Ensure the active power balance of the system demand and supply

**Current Hypothesis:** {current_hypothesis.hypothesis_text}

**Optimization Progress:**
- Total evaluations: {len(optimization_history)}
- Best objective value: {best_value:.4f}
- Recent samples analyzed: {len(recent_samples)}

**Exploration Statistics (per parameter):**
{json.dumps(exploration_stats[:10], indent=2)}

You can refer the grid topology, bus and component details, and other relevant information through this website:
https://matpower.org/docs/ref/matpower5.0/case118.html

**Your Task:** Analyze the exploration patterns and recommend boundary adjustments to maximize the objective value:

1. **Shrink**: If samples cluster in a subregion, narrow bounds to intensify search
2. **Expand**: If samples hit boundary edges frequently, widen bounds to explore further
3. **Shift**: If optimal region appears offset from center, shift bounds without changing size
4. **Maintain**: If exploration is balanced, keep current bounds

    For IEEE118 (bus IDs 0-117), consider:
    - Generator bounds: P_min to P_max and Q_min to Q_max (p.u., relative to each generator's rated P_max and Q_max) (For active power only move generators  in region {region_from}, For reactive you can move any generators)
    - Load bounds: typical 0.8-1.2× nominal load in MW unit (Only move active power load with bus id in region {region_to})
    - Renewable bounds: 0 to P_max in MW unit
    - Storage bounds: -P_max (discharge) to P_max (charge) in MW unit
    - Physical feasibility constraints
    - Slowly increment the power flow from region {region_from} to region {region_to} to ensure the new boundaries lead to a critical operating state with high loading on the target corridor lines.
    - Use the provided knowledge base (`kb_data`) as a RAG knowledge base for factual context and component ratings.

**Output Format:** Return a single JSON object:
```json
{{
    "analysis": "Brief analysis of exploration patterns",
    "adjustments": [
        {{
            "param_index": 0,
            "param_name": "P_gen_3" or "Q_gen_3" or "P_load_1" or "Q_load_1",
            "action": "shrink|expand|shift|maintain",
            "new_bounds": [min, max]
            "reasoning": "Why this adjustment"
        }}
    ],
    "overall_recommendation": "shrink_search|expand_search|shift_focus|maintain",
    "confidence": 0.0-1.0
}}
```
Note: 
- You can adjust genrator active/reactive power bounds, load bounds, renewable outputs
- If best objective value is -1000000000, thus it means the grid's voltage violations or transmission lines powerflow or the transient voltage/frequency/rotor angle have exceeded the tolerable save limit of the power system and you have to reduce the lines power flow by trying different combinations of decision variables
Provide adjustments only for parameters that need changes (max 10 most critical). Return only the JSON object."""
            

        if strategic_goal.objective_type == "maximize_corridor_renewable":
            prompt = f"""You are analyzing the search space exploration for Bayesian optimization on the IEEE 39-bus system.

**Context:**  You are searching the power system critical operating state through maximizing the power flow of a group of sensitive transmission lines that serves as a connecting corridor between 2 
generation and load islands/regions in the power grid. The first region being the collection of generators, loads, and other components in buses with bus_id = {Area_1_buses}. While the second region being the rest of the buses in the power system.
Thus the group of transmission lines which serve as a connecting corridor between these 2 regions are these 5 lines -> buses_from = {Corridor_lines_from} buses_to = {Corridor_lines_to} (noted by their respective original bus_id and destinated bus_id).
On top of that, we also add a DFIG wind turbine at bus [0,3,7,15,25] with maximum active power output of 100 MW per turbine, wind speed of 15 m/s, andconstant PF of 0.9, it's uncertainty is modeled using Monte Carlo Simulation + LHS sampling (you don't need to provide an operational state boundary for the output, but you need to consider this uncertainty element when devising other 
equipments operational state boundary).
After that, devise an operational state boundaries as a search space for the bayesian optimization to explore/sample, this is expected to lead to a  critical operating state with high loading on the target corridor lines.

(This is Important!)
- increase the transmission power flows from region {region_from} to region {region_to} incrementally to form the new operatonal state boundaries as the output

**Current Hypothesis:** {current_hypothesis.hypothesis_text}

**Optimization Progress:**
- Total evaluations: {len(optimization_history)}
- Best objective value: {best_value:.4f}
- Recent samples analyzed: {len(recent_samples)}

**Exploration Statistics (per parameter):**
{json.dumps(exploration_stats[:10], indent=2)}


**Your Task:** Analyze the exploration patterns and recommend boundary adjustments to maximize the objective value:

1. **Shrink**: If samples cluster in a subregion, narrow bounds to intensify search
2. **Expand**: If samples hit boundary edges frequently, widen bounds to explore further
3. **Shift**: If optimal region appears offset from center, shift bounds without changing size
4. **Maintain**: If exploration is balanced, keep current bounds

    For IEEE39 (bus IDs 0-38), consider:
    - Generator bounds: P_min to P_max and Q_min to Q_max (p.u., relative to each generator's rated P_max and Q_max) (For active power only move generators  with bus id in {gen_to_move})
    - Load bounds: typical 0.8-1.2× nominal load in MW unit (Only move load with bus id in {load_to_move})
    - Physical feasibility constraints
    - Slowly increment the power flow from region {region_from} to region {region_to} to ensure the new boundaries lead to a critical operating state with high loading on the target corridor lines.
    - Use the provided knowledge base (`kb_data`) as a RAG knowledge base for factual context and component ratings.

**Output Format:** Return a single JSON object:
```json
{{
    "analysis": "Brief analysis of exploration patterns",
    "adjustments": [
        {{
            "param_index": 0,
            "param_name": "P_gen_3" or "Q_gen_3" or "P_load_1" or "Q_load_1",
            "action": "shrink|expand|shift|maintain",
            "new_bounds": [min, max]
            "reasoning": "Why this adjustment"
        }}
    ],
    "overall_recommendation": "shrink_search|expand_search|shift_focus|maintain",
    "confidence": 0.0-1.0
}}
```
Note: 
- You can adjust genrator active/reactive power bounds, load bounds, renewable outputs, storage charge/discharge limits.
- If best objective value is -1000000000, thus it means the grid's voltage violations or transmission lines powerflow or the transient voltage/frequency/rotor angle have exceeded the tolerable save limit of the power system and you have to reduce the lines power flow by trying different combinations of decision variables
Provide adjustments only for parameters that need changes (max 10 most critical). Return only the JSON object."""
        

        elif strategic_goal.objective_type == "maximize_generation":
            prompt = f"""You are analyzing the search space exploration for Bayesian optimization on the IEEE 39-bus system.

**Context:** You are searching the power system critical operating state through maximizing the generator's active power output in the power grid. 

Note : Each bus number mentioned above is already subtracted by 1 (0-38)

**Current Hypothesis:** {current_hypothesis.hypothesis_text}

**Optimization Progress:**
- Total evaluations: {len(optimization_history)}
- Best objective value: {best_value:.4f}
- Recent samples analyzed: {len(recent_samples)}

**Exploration Statistics (per parameter):**
{json.dumps(exploration_stats[:10], indent=2)}

**Your Task:** Analyze the exploration patterns and recommend boundary adjustments to maximize the objective value:

1. **Shrink**: If samples cluster in a subregion, narrow bounds to intensify search
2. **Expand**: If samples hit boundary edges frequently, widen bounds to explore further
3. **Shift**: If optimal region appears offset from center, shift bounds without changing size
4. **Maintain**: If exploration is balanced, keep current bounds

    For IEEE39 (bus IDs 0-38), consider:
    - Generator bounds: P_min to P_max and Q_min to Q_max (p.u., relative to each generator's rated P_max and Q_max)
    - Load bounds: typical 0.8-1.2× nominal load in MW unit
    - Voltage bounds: 0.9-1.1 p.u.
    - Renewable bounds: 0 to P_max in MW unit
    - Storage bounds: -P_max (discharge) to P_max (charge) in MW unit
    - Physical feasibility constraints
    - Slowly increment/maximize the generators' active power output while monitoring the system static and transient stability in normal and N-1 contingencies scenario
    - Use the provided knowledge base (`kb_data`) as a RAG knowledge base for factual context and component ratings.

**Output Format:** Return a single JSON object:
```json
{{
    "analysis": "Brief analysis of exploration patterns",
    "adjustments": [
        {{
            "param_index": 0,
            "param_name": "P_gen_3" or "Q_gen_3" or "P_load_1" or "Q_load_1",
            "action": "shrink|expand|shift|maintain",
            "new_bounds": [min, max]
            "reasoning": "Why this adjustment"
        }}
    ],
    "overall_recommendation": "shrink_search|expand_search|shift_focus|maintain",
    "confidence": 0.0-1.0
}}
```
Note: 
- You can adjust genrator active/reactive power bounds, load bounds, renewable outputs, storage charge/discharge limits.
- If best objective value is -1000000000, thus it means the grid's voltage violations or transmission lines powerflow or the transient voltage/frequency/rotor angle have exceeded the tolerable save limit of the power system and you have to reduce the lines power flow by trying different combinations of decision variables
Provide adjustments only for parameters that need changes (max 15 most critical). Return only the JSON object."""

        return prompt


class CognitiveAgent:
    """
    Cognitive Agent - LLM-based virtual expert.
    
    This is the "brain" of the ACOC-GAF framework, providing strategic
    guidance to the Bayesian optimization process.
    """
    
    def __init__(self, config: CognitiveAgentConfig, knowledge_base: KnowledgeBase):
        """
        Initialize cognitive agent.
        
        Args:
            config: Agent configuration
            knowledge_base: Domain knowledge base
        """
        self.config = config
        self.kb = knowledge_base
        self.current_hypothesis = None
        self.guidance_weight = config.cognitive_guidance_weight
        
        # Initialize LLM interface (in production, use OpenAI API, etc.)
        self.llm_interface = self._initialize_llm()
    
    def _initialize_llm(self) -> Any:
        """
        Initialize LLM interface.
        
        In production, this would connect to OpenAI, Anthropic, Google, etc.
        For this implementation, we provide a mock interface.
        """
        # Read raw value then normalize: strip whitespace and lowercase for robust matching
        raw_llm = getattr(self.config, 'llm_model', None)
        llm_model = (str(raw_llm).strip().lower() if raw_llm is not None else "mock")

        # Debug/logging to help diagnose why a selection might not match
        print(f"LLM model config: raw={repr(raw_llm)}, normalized={llm_model}")

        # OpenAI / GPT-4 selection (accept variants like 'gpt-4' or 'openai')
        if "gpt4" in llm_model or "gpt-4" in llm_model or "openai" in llm_model:
            api_key = getattr(self.config, 'openai_api_key', None)
            return OpenAILLMInterface(self.config, api_key=api_key)

        # HuggingFace family selection 
        else:
            # Preserve variant (e.g. 'gpt2-medium') if provided, otherwise default to 'gpt2'
            model_name = llm_model 
            return HuggingFaceLLMInterface(self.config, model_name=model_name)

        # else:
        #     # Unknown value: fall back to mock but log for visibility
        #     print(f"Unknown llm_model '{llm_model}' in config; falling back to MockLLMInterface")
        #     return MockLLMInterface(self.config)
    
    def generate_hypothesis(
        self,
        strategic_goal: StrategicGoal,
        grid_state: PowerGridState,
        param_state: Optional[Dict[str, float]]
    ) -> CognitiveHypothesis:
        """
        Generate operational hypothesis from strategic goal.
        
        This implements the cognitive reasoning process described in the paper.
        
        Args:
            strategic_goal: High-level strategic goal
            grid_state: Current grid state for context
            param_state: Dictionary mapping parameter names to their values
            
        Returns:
            CognitiveHypothesis with structured parameters
        """
        # Update KB with current grid topology
        self.kb.update_from_grid_state(grid_state)
        
        # Query KB for relevant context
        kb_context = self._gather_kb_context(strategic_goal)

        # Build prompt
        prompt = PromptBuilder.build_hypothesis_generation_prompt_2(
            strategic_goal,
            kb_context,
            param_state= param_state
        )
        
        # Query LLM
        llm_response = self.llm_interface.query(prompt)
        #llm_response = []
        # Parse response to CognitiveHypothesis
        hypothesis = self._parse_hypothesis_response(llm_response)
        
        self.current_hypothesis = hypothesis
        return hypothesis
    
    def generate_base_state(
        self,
        grid_state: PowerGridState
    ) -> CognitiveHypothesis:
        """
        Generate operational hypothesis from strategic goal.
        
        This implements the cognitive reasoning process described in the paper.
        
        Args:
            strategic_goal: High-level strategic goal
            grid_state: Current grid state for context
            
        Returns:
            CognitiveHypothesis with structured parameters
        """
        # Update KB with current grid topology
        self.kb.update_from_grid_state(grid_state)
        
        kb_context = {}
        kb_context["system_information detail"] = self.kb.query(
            "get_state_info",
            {"categories": ["system_overview", "areas"], "max_tokens": 2000}
        )
        
        # Build prompt
        prompt = PromptBuilder.build_base_state_generation_prompt(
            kb_context
        )
        # Query LLM
        llm_response = self.llm_interface.query(prompt)
        
        # Parse response into CognitiveHypothesis using the base-state–specific parser
        #base_state = self._parse_base_state_response(llm_response)
        base_state = self._parse_hypothesis_response(llm_response)
        return base_state
    
    def update_guidance(
        self,
        optimization_history: List[Tuple[np.ndarray, float]],
        iteration: int
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Update cognitive guidance based on optimization progress.
        
        Args:
            optimization_history: History of evaluations
            iteration: Current iteration number
            
        Returns:
            Tuple of (updated_guidance_weight, guidance_function_params)
        """
        # Decay guidance weight over time
        base_decay = self.config.cognitive_guidance_weight * np.exp(
            -self.config.guidance_decay_rate * iteration
        )
        self.guidance_weight = max(base_decay, self.config.min_guidance_weight)
        
        # If we have enough history, ask LLM for guidance adjustment
        if len(optimization_history) > 8 and iteration % self.config.weight_update_frequency == 0:
            best_value = max([val for _, val in optimization_history])
            
            prompt = PromptBuilder.build_guidance_update_prompt(
                self.current_hypothesis,
                optimization_history,
                best_value
            )
            
            llm_response = self.llm_interface.query(prompt)
            #print("Update guidance response: \n\n", llm_response)
            adjustment = self._parse_guidance_update(llm_response)
            
            if adjustment.get("recommendation") == "adjust":
                print("adjust to", adjustment.get("adjusted_guidance_weight", self.guidance_weight))
                self.guidance_weight = adjustment.get("adjusted_guidance_weight", self.guidance_weight)
        
        # Generate guidance function parameters
        guidance_params = self._generate_guidance_function()
        
        
        return self.guidance_weight, guidance_params
    
    def update_boundaries(
        self,
        strategic_goal: StrategicGoal,
        optimization_history: List[Tuple[np.ndarray, float]],
        current_bounds: List[Tuple[float, float]],
        param_names: List[str],
        iteration: int
    ) -> Optional[List[Tuple[float, float]]]:
        """
        Update search space boundaries based on optimization progress.
        
        Args:
            optimization_history: History of evaluations
            current_bounds: Current parameter bounds
            param_names: Names of parameters
            iteration: Current iteration number
            
        Returns:
            Updated bounds or None if no update needed
        """
        # Only update boundaries periodically
        boundary_update_freq = getattr(self.config, 'boundary_update_frequency', 5)
        if iteration % boundary_update_freq != 0 or len(optimization_history) < 3:
            return None
        
        # Get best value for context
        best_value = max([val for _, val in optimization_history])
        
        # Build prompt
        prompt = PromptBuilder.build_boundary_adjustment_prompt(
            strategic_goal,
            self.current_hypothesis,
            optimization_history,
            current_bounds,
            param_names,
            best_value
        )
        
        # Query LLM
        llm_response = self.llm_interface.query(prompt)
        #print("Update bounds response: \n\n", llm_response)
        print(llm_response)
        # Parse response
        adjustments = self._parse_boundary_adjustment(llm_response)
        
        if adjustments and adjustments.get("overall_recommendation") != "maintSystemConfig.min_history_updatein":
            # Apply adjustments
            new_bounds = list(current_bounds)  # Copy current bounds
            
            for adj in adjustments.get("adjustments", []):
                param_idx = adj.get("param_index")
                new_bound = adj.get("new_bounds")
                
                if param_idx is not None and new_bound is not None and param_idx < len(new_bounds):
                    # Validate bounds are sensible
                    if len(new_bound) == 2 and new_bound[0] < new_bound[1]:
                        new_bounds[param_idx] = tuple(new_bound)
                        
                        #Printing adjustment info
                        action = adj.get("action", "adjust")
                        param_name = adj.get("param_name", f"param_{param_idx}")
                        print(f"   🔧 Boundary {action}: {param_name} -> {new_bound}")

            return new_bounds
        
        return None
    
    def _gather_kb_context(self, strategic_goal: StrategicGoal = None) -> Dict[str, Any]:
        """
        Gather relevant context from knowledge base using RAG-optimized retrieval.
        
        This method efficiently retrieves compact, high-relevance KB entries based on
        the strategic goal, optimized for LLM context window usage.
        """
        context = {}
        
        # 1. Get compact system overview
        context["system_overview"] = self.kb.query(
            "get_compact_summary",
            {"categories": ["system_overview"], "max_tokens": 200}
        )
        
        # 2. Get control concept information
        if strategic_goal.objective_type:
            concept_info = self.kb.query("get_control_concept", {"concept": strategic_goal.objective_type})
            if concept_info:
                # context["target_concept"] = {
                # if iteration % boundary_update_freq != 0 or len(optimization_history) < SystemConfig.min_history_update:ry": concept_info.get("summary", ""),
                #     "key_equations": concept_info.get("key_equations", []),
                #     "control_variables": concept_info.get("control_variables", [])
                # }
                context["target_concept"] = {
                    "name": strategic_goal.objective_type,
                    "Information Summary": concept_info
                }
        
        # 3. Get area/region information
        if strategic_goal.target_region:
            # Try to match region to area
            area_id = None
            if "1" in str(strategic_goal.target_region) or "western" in str(strategic_goal.target_region).lower():
                area_id = "area_1"
            elif "2" in str(strategic_goal.target_region) or "central" in str(strategic_goal.target_region).lower():
                area_id = "area_2"
            elif "3" in str(strategic_goal.target_region) or "southern" in str(strategic_goal.target_region).lower():
                area_id = "area_3"
            
            if area_id:
                area_info = self.kb.query("get_area_info", {"area_id": area_id})
                if area_info:
                    context["target_area"] = {
                        "name": area_info.get("name", ""),
                        "summary": area_info.get("summary", ""),
                        "generators": area_info.get("generators", []),
                        "critical_corridors": area_info.get("critical_corridors", []),
                        "characteristics": area_info.get("characteristics", "")
                    }
        
        # 4. Search for relevant extreme scenarios by tags
        scenario_tags = []
        if "corridor" in str(strategic_goal.description).lower() or "transfer" in str(strategic_goal.description).lower():
            scenario_tags.extend(["corridor", "transfer", "thermal"])
        if "voltage" in str(strategic_goal.description).lower():
            scenario_tags.extend(["voltage", "collapse", "stability"])
        if "contingency" in str(strategic_goal.description).lower() or "n-1" in str(strategic_goal.description).lower():
            scenario_tags.extend(["contingency", "n-1"])
        
        if scenario_tags:
            scenario_results = self.kb.query(
                "search_by_tags",
                {"tags": scenario_tags, "max_results": 3}
            )
            if scenario_results:
                context["relevant_scenarios"] = [
                    {
                        "key": r["key"],
                        "summary": r["data"].get("summary", ""),
                        "tuning_guidance": r["data"].get("tuning_guidance", {})
                    }
                    for r in scenario_results[:2]  # Top 2 scenarios
                ]
        
        # 5. Get critical contingencies
        critical_contingencies = self.kb.query("get_critical_contingencies", {})
        if critical_contingencies:
            context["critical_contingencies"] = [
                {
                    "type": c.get("type"),
                    "component": c.get("component"),
                    "impact": c.get("impact", ""),
                    "scenario": c.get("scenario", "")
                }
                for c in critical_contingencies[:5]  # Top 5 contingencies
            ]
        
        # 6. Get parameter relationships/sensitivities
        sensitivities = self.kb.query("get_sensitivity_info", {})
        if sensitivities:
            context["key_sensitivities"] = [
                {
                    "from": s["from"],
                    "to": s["to"],
                    "mechanism": s.get("mechanism", ""),
                    "sensitivity": s.get("sensitivity", "")
                }
                for s in sensitivities[:5]  # Top 5 sensitivities
            ]
        
        # 7. Get high-importance buses and generators for reference
        important_entities = self.kb.query(
            "search_by_importance",
            {"threshold": 0.85, "categories": ["buses", "generators"]}
        )
        if important_entities:
            context["critical_components"] = {
                "buses": [e["key"] for e in important_entities if e["category"] == "buses"][:5],
                "generators": [e["key"] for e in important_entities if e["category"] == "generators"][:5]
            }
        
        return context
    
    def _parse_hypothesis_response(self, llm_response: str) -> CognitiveHypothesis:
        """Parse LLM response into CognitiveHypothesis and display to terminal"""
        # Coerce response to string if it's not already (handles HF client objects)
        try:
            if not isinstance(llm_response, str):
                # Try to extract textual content from common response shapes
                if isinstance(llm_response, dict):
                    # dict from API
                    choices = llm_response.get('choices') or []
                    if choices:
                        first = choices[0]
                        msg = first.get('message') or first
                        content_field = None
                        if isinstance(msg, dict):
                            content_field = msg.get('content') or msg.get('text')
                        if isinstance(content_field, str):
                            llm_text = content_field
                        elif isinstance(content_field, list):
                            parts = []
                            for seg in content_field:
                                if isinstance(seg, dict):
                                    parts.append(seg.get('text','') or seg.get('content',''))
                                elif isinstance(seg, str):
                                    parts.append(seg)
                            llm_text = ''.join(parts)
                        else:
                            llm_text = str(llm_response)
                    else:
                        llm_text = str(llm_response)
                elif hasattr(llm_response, 'choices'):
                    # pydantic-like object from HF client
                    try:
                        choices = llm_response.choices
                        if len(choices) > 0:
                            first = choices[0]
                            msg = getattr(first, 'message', first)
                            content_field = getattr(msg, 'content', None) or getattr(msg, 'text', None)
                            if isinstance(content_field, str):
                                llm_text = content_field
                            elif isinstance(content_field, list):
                                parts = []
                                for seg in content_field:
                                    if isinstance(seg, dict):
                                        parts.append(seg.get('text','') or seg.get('content',''))
                                    elif isinstance(seg, str):
                                        parts.append(seg)
                                    else:
                                        parts.append(str(seg))
                                llm_text = ''.join(parts)
                            else:
                                llm_text = str(llm_response)
                        else:
                            llm_text = str(llm_response)
                    except Exception:
                        llm_text = str(llm_response)
                else:
                    llm_text = str(llm_response)
            else:
                llm_text = llm_response
        except Exception:
            llm_text = str(llm_response)

        try:
            # Extract JSON from response
            start_idx = llm_text.find('{')
            end_idx = llm_text.rfind('}') + 1
            json_str = llm_text[start_idx:end_idx]
            data = json.loads(json_str)
            
            # Helper: robust formatter for pattern values (handles [min,max], [[ids], [min,max]], scalars)
            def _format_pattern_values(values):
                try:
                    # Common case: numeric range [min, max]
                    if isinstance(values, (list, tuple)) and len(values) == 2:
                        a, b = values
                        # If first element is a list of ids and second is a numeric range
                        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(b) == 2 and all(isinstance(x, (int, float)) for x in b):
                            return f"{list(a)}: {b[0]:.2f} - {b[1]:.2f}"
                        # If first element is a list of ids and second is a numeric scalar
                        if isinstance(a, (list, tuple)) and isinstance(b, (int, float)):
                            return f"{list(a)}: {b:.2f}"
                        # If both are numeric scalars
                        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                            return f"{a:.2f} - {b:.2f}"
                        # Fallback: stringify
                        return f"{a} - {b}"
                    # If it's a single numeric value
                    if isinstance(values, (int, float)):
                        return f"{values:.2f}"
                    # Otherwise stringify safely
                    return str(values)
                except Exception:
                    return str(values)

            # Optionally display hypothesis details in terminal (controlled by config)
            if getattr(self.config, 'print_hypothesis', True):
                print("\n" + "=" * 70)
                print("🧠 COGNITIVE HYPOTHESIS GENERATED")
                print("=" * 70)

                if "chain_of_thought" in data:
                    print(f"\n💭 Chain of Thought:")
                    print(f"   {data['chain_of_thought']}")

                if "hypothesis_text" in data:
                    print(f"\n📋 Hypothesis:")
                    print(f"   {data['hypothesis_text']}")

                if "generation_pattern" in data and data["generation_pattern"]:
                    print(f"\n⚡ Generation Pattern:")
                    for region, values in data["generation_pattern"].items():
                        print(f"   • {region}: {_format_pattern_values(values)}")

                if "load_pattern" in data and data["load_pattern"]:
                    print(f"\n🏭 Load Pattern:")
                    for region, values in data["load_pattern"].items():
                        print(f"   • {region}: {_format_pattern_values(values)}")

                if "renewable_pattern" in data and data["renewable_pattern"]:
                    print(f"\n🌞 Renewable Pattern:")
                    for source, values in data["renewable_pattern"].items():
                        print(f"   • {source}: {_format_pattern_values(values)}")

                if "storage_pattern" in data and data["storage_pattern"]:
                    print(f"\n🔋 Storage Pattern:")
                    for source, values in data["storage_pattern"].items():
                        print(f"   • {source}: {_format_pattern_values(values)}")

                if "voltage_pattern" in data and data["voltage_pattern"]:
                    print(f"\n🔋 Voltage Pattern:")
                    for source, values in data["voltage_pattern"].items():
                        print(f"   • {source}: {_format_pattern_values(values)}")

                if "focus_contingency" in data:
                    print(f"\n⚠️  Focus Contingency:")
                    print(f"   {data['focus_contingency']}")

                if "confidence" in data:
                    confidence_pct = data["confidence"] * 100
                    print(f"\n📊 Confidence: {confidence_pct:.1f}%")

                print("=" * 70 + "\n")
            
            hypothesis = CognitiveHypothesis(
                hypothesis_text=data.get("hypothesis_text", ""),
                generation_pattern=data.get("generation_pattern", {}),
                load_pattern=data.get("load_pattern", {}),
                renewable_pattern=data.get("renewable_pattern", {}),
                storage_pattern=data.get("storage_pattern", {}),
                voltage_pattern=data.get("voltage_pattern", {}),
                focus_contingency=data.get("focus_contingency"),
                search_space_prior=data,
                confidence=data.get("confidence", 0.8)
            )
            
            return hypothesis
            
        except (json.JSONDecodeError, ValueError) as e:
            print(f"\n⚠️  Warning: Could not parse LLM response as JSON: {e}")
            print("   Using default hypothesis\n")
            
            # Fallback to default hypothesis
            return CognitiveHypothesis(
                hypothesis_text="Default exploration hypothesis",
                generation_pattern={},
                load_pattern={},
                renewable_pattern={},
                storage_pattern={},
                voltage_pattern={}
            )
    
    def _parse_base_state_response(self, llm_response: str) -> CognitiveHypothesis:
        """
        Parse LLM response from build_base_state_generation_prompt into a CognitiveHypothesis.

        The base-state prompt returns SINGLE numeric values per parameter (not [min,max] ranges).
        This parser:
          1. Extracts the JSON object from the raw LLM text.
          2. Reads single-value patterns (generation_pattern, load_pattern, renewable_pattern,
             storage_pattern, bus_pattern) and widens them to a narrow ±2% bracket so the
             existing HierarchicalBoundaryGenerator is compatible without changes.
          3. Preserves param_vector, param_names, and validation_expectation inside
             search_space_prior for downstream direct use (e.g. seeding the initial sample).
          4. Falls back to _parse_hypothesis_response on parse failure.
        """
        import re

        # ── 1. Coerce to string (reuse same logic as _parse_hypothesis_response) ──────
        try:
            if not isinstance(llm_response, str):
                if isinstance(llm_response, dict):
                    choices = llm_response.get('choices') or []
                    if choices:
                        first = choices[0]
                        msg = first.get('message') or first
                        if isinstance(msg, dict):
                            content_field = msg.get('content') or msg.get('text')
                        else:
                            content_field = None
                        if isinstance(content_field, str):
                            llm_text = content_field
                        elif isinstance(content_field, list):
                            llm_text = ''.join(
                                seg.get('text', '') if isinstance(seg, dict) else str(seg)
                                for seg in content_field
                            )
                        else:
                            llm_text = str(llm_response)
                    else:
                        llm_text = str(llm_response)
                elif hasattr(llm_response, 'choices'):
                    try:
                        first = llm_response.choices[0]
                        msg = getattr(first, 'message', first)
                        content_field = getattr(msg, 'content', None) or getattr(msg, 'text', None)
                        if isinstance(content_field, str):
                            llm_text = content_field
                        elif isinstance(content_field, list):
                            llm_text = ''.join(
                                seg.get('text', '') if isinstance(seg, dict) else str(seg)
                                for seg in content_field
                            )
                        else:
                            llm_text = str(llm_response)
                    except Exception:
                        llm_text = str(llm_response)
                else:
                    llm_text = str(llm_response)
            else:
                llm_text = llm_response
        except Exception:
            llm_text = str(llm_response)

        # ── 2. Extract JSON ───────────────────────────────────────────────────────────
        try:
            start_idx = llm_text.find('{')
            end_idx   = llm_text.rfind('}') + 1
            if start_idx == -1 or end_idx <= start_idx:
                raise ValueError("No JSON object found in LLM response.")
            json_str = llm_text[start_idx:end_idx]
            data = json.loads(json_str)
        except (json.JSONDecodeError, ValueError) as e:
            print(f"\n⚠️  [base_state parser] Could not parse JSON: {e}")
            print("   Falling back to generic hypothesis parser.")
            return self._parse_hypothesis_response(llm_response)

        # ── 3. Helper: widen a single scalar value to a narrow ±band bracket ─────────
        def _to_range(value, band: float = 0.02):
            """Convert a single numeric value to [v*(1-band), v*(1+band)].
            Handles already-list inputs (pass-through) and non-numeric fallbacks.
            """
            if isinstance(value, (list, tuple)) and len(value) == 2:
                # Already a range – return as-is (model may have output [min,max])
                return [float(value[0]), float(value[1])]
            try:
                v = float(value)
                delta = max(abs(v) * band, 1e-3)      # minimum 0.001 MW gap
                return [round(v - delta, 6), round(v + delta, 6)]
            except (TypeError, ValueError):
                return [0.0, 0.0]

        # ── 4. Parse pattern fields → convert scalars to ranges ──────────────────────
        raw_gen  = data.get('generation_pattern', {}) or {}
        raw_load = data.get('load_pattern', {}) or {}
        raw_ren  = data.get('renewable_pattern', {}) or {}
        raw_stor = data.get('storage_pattern', {}) or {}
        raw_bus  = data.get('bus_pattern', {}) or {}

        generation_pattern = {k: _to_range(v) for k, v in raw_gen.items()}
        load_pattern       = {k: _to_range(v) for k, v in raw_load.items()}
        renewable_pattern  = {k: _to_range(v) for k, v in raw_ren.items()}

        # ── 4b. Build a unified param_value_dict: name → single scalar ───────────────
        #   Used by extract_base_state_vector() to construct an ordered numpy array.
        def _extract_scalar(v) -> float:
            """Return the scalar centre of a value (handles raw scalars and [min,max] pairs)."""
            if isinstance(v, (list, tuple)) and len(v) == 2:
                return float(v[0] + v[1]) / 2.0
            try:
                return float(v)
            except (TypeError, ValueError):
                return 0.0

        param_value_dict: Dict[str, float] = {}
        for _src in (raw_gen, raw_load, raw_ren, raw_stor, raw_bus):
            for k, v in _src.items():
                param_value_dict[k] = _extract_scalar(v)

        # LLM's explicit param_names/param_vector takes priority when present and aligned
        llm_pnames  = data.get('param_names',  []) or []
        llm_pvector = data.get('param_vector', []) or []
        if llm_pnames and llm_pvector and len(llm_pnames) == len(llm_pvector):
            for _name, _val in zip(llm_pnames, llm_pvector):
                try:
                    param_value_dict[str(_name)] = float(_val)
                except (TypeError, ValueError):
                    pass

        # ── 5. Print parsed base state to terminal ────────────────────────────────────
        if getattr(self.config, 'print_hypothesis', True):
            print("\n" + "=" * 70)
            print("🔧 BASE STATE GENERATED (Convergence target)")
            print("=" * 70)

            if data.get('chain_of_thought'):
                print(f"\n💭 Chain of Thought:")
                print(f"   {data['chain_of_thought'][:500]}..." if len(data.get('chain_of_thought','')) > 500
                      else f"   {data['chain_of_thought']}")

            if data.get('hypothesis_text'):
                print(f"\n📋 Base State Summary:")
                print(f"   {data['hypothesis_text']}")

            if generation_pattern:
                print(f"\n⚡ Generation (point → ±2% band):")
                for k, v in list(generation_pattern.items())[:8]:
                    print(f"   • {k}: {v[0]:.2f} – {v[1]:.2f} MW")

            if load_pattern:
                print(f"\n🏭 Load (point → ±2% band):")
                for k, v in list(load_pattern.items())[:8]:
                    print(f"   • {k}: {v[0]:.2f} – {v[1]:.2f} MW")

            val = data.get('validation_expectation', {})
            if val:
                cs = val.get('checks_summary', {})
                print(f"\n✅ Validation expectation:")
                print(f"   PF converged: {val.get('expected_pf_converged')} | "
                      f"N-1 secure: {val.get('expected_n1_secure')}")
                print(f"   Base max loading: {cs.get('base_max_line_loading_frac', 'n/a')} | "
                      f"Worst contingency loading: {cs.get('worst_contingency_max_loading_frac', 'n/a')}")
                print(f"   Voltage violations (base/cont): "
                      f"{cs.get('num_voltage_violations_base', 'n/a')} / "
                      f"{cs.get('num_voltage_violations_worst_cont', 'n/a')}")

            if data.get('param_vector'):
                print(f"\n📐 param_vector length: {len(data['param_vector'])} entries")

            confidence_pct = float(data.get('confidence', 0.8)) * 100
            print(f"\n📊 Confidence: {confidence_pct:.1f}%")
            print("=" * 70 + "\n")

        # ── 6. Build search_space_prior (includes raw data + extra fields) ────────────
        search_space_prior = dict(data)  # full raw dict preserved
        # Overwrite pattern fields with the range-converted versions
        search_space_prior['generation_pattern'] = generation_pattern
        search_space_prior['load_pattern']       = load_pattern
        search_space_prior['renewable_pattern']  = renewable_pattern
        # Keep storage_pattern and bus_pattern raw for reference (boundary generator handles)
        search_space_prior['storage_pattern']    = raw_stor
        search_space_prior['bus_pattern']        = raw_bus
        # Unified scalar lookup used by extract_base_state_vector()
        search_space_prior['param_value_dict']   = param_value_dict

        # ── 7. Return CognitiveHypothesis ─────────────────────────────────────────────
        return param_value_dict

    def extract_base_state_vector(self, param_names: List[str]) -> np.ndarray:
        """
        Build a 1-D numpy array ordered by param_names from the most recently
        parsed base_state (stored in current_hypothesis.search_space_prior).

        Lookup priority:
          1. LLM param_names / param_vector mapping (written into param_value_dict
             during _parse_base_state_response when they are present and aligned).
          2. Values from generation_pattern, load_pattern, renewable_pattern,
             storage_pattern, bus_pattern (also merged into param_value_dict).
          3. Fallback: 0.0 for any name not found (with a warning printed).

        Args:
            param_names: Canonical parameter ordering produced by
                         HierarchicalBoundaryGenerator.generate_boundaries().

        Returns:
            np.ndarray of shape (len(param_names),).
        """
        if self.current_hypothesis is None:
            print("⚠️  [extract_base_state_vector] No hypothesis available – returning zeros.")
            return np.zeros(len(param_names))

        param_value_dict: Dict[str, float] = (
            self.current_hypothesis.search_space_prior.get('param_value_dict', {})
        )

        vector = np.array(
            [param_value_dict.get(name, 0.0) for name in param_names],
            dtype=float
        )

        missing = [n for n in param_names if n not in param_value_dict]
        if missing:
            print(f"⚠️  [extract_base_state_vector] {len(missing)} name(s) not in base_state "
                  f"(defaulted to 0.0): {missing[:6]}{'...' if len(missing) > 6 else ''}")

        return vector

    def _parse_guidance_update(self, llm_response: str) -> Dict[str, Any]:
        """Parse guidance update response.

        Expected fields (example):

          "analysis": "Your analysis of the current progress...",
          "recommendation": "maintain" | "adjust" | "intensify",
          "adjusted_guidance_weight": 0.5,
          "reasoning": "Why this recommendation..."

        Strategy:
        - Try to extract a JSON object from the response and parse it.
        - If JSON parsing fails, fall back to regex extraction that looks for the four keys.
        - Return a dict with keys: 'analysis','recommendation','adjusted_guidance_weight','reasoning'.
        """
        import re

        # Default result
        result = {
            "analysis": None,
            "recommendation": "maintain",
            "adjusted_guidance_weight": None,
            "reasoning": None,
        }

        # 1) Try JSON extraction first (handles full JSON responses)
        try:
            start_idx = llm_response.find('{')
            end_idx = llm_response.rfind('}') + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = llm_response[start_idx:end_idx]
                data = json.loads(json_str)
                # Map expected fields if present
                if isinstance(data, dict):
                    if "analysis" in data:
                        result["analysis"] = data.get("analysis")
                    if "recommendation" in data:
                        rec = data.get("recommendation")
                        if isinstance(rec, str):
                            rec = rec.strip().lower()
                            if rec in ("maintain", "adjust", "intensify"):
                                result["recommendation"] = rec
                            else:
                                result["recommendation"] = rec
                    if "adjusted_guidance_weight" in data:
                        try:
                            result["adjusted_guidance_weight"] = float(data.get("adjusted_guidance_weight"))
                        except Exception:
                            result["adjusted_guidance_weight"] = None
                    if "reasoning" in data:
                        result["reasoning"] = data.get("reasoning")

                return result
        except Exception:
            # Fall through to regex-based extraction
            pass

        # 2) Regex fallback for looser outputs (handles text or partial JSON)
        try:
            # Helper to capture a quoted string value (single or double quotes), non-greedy, across lines
            def capture_str(key: str):
                m = re.search(rf'["\']{key}["\']\s*:\s*["\'](.*?)["\']', llm_response, re.I | re.S)
                return m.group(1).strip() if m else None

            analysis = capture_str("analysis")
            if analysis:
                result["analysis"] = analysis

            reasoning = capture_str("reasoning")
            if reasoning:
                result["reasoning"] = reasoning

            # recommendation: look for the known keywords
            mrec = re.search(r'"recommendation"\s*:\s*"?(maintain|adjust|intensify)"?', llm_response, re.I)
            if not mrec:
                mrec = re.search(r"'recommendation'\s*:\s*'?(maintain|adjust|intensify)'?", llm_response, re.I)
            if mrec:
                result["recommendation"] = mrec.group(1).lower()

            # adjusted_guidance_weight: numeric
            mweight = re.search(r'"adjusted_guidance_weight"\s*:\s*([0-9]*\.?[0-9]+)', llm_response, re.I)
            if not mweight:
                mweight = re.search(r"'adjusted_guidance_weight'\s*:\s*([0-9]*\.?[0-9]+)", llm_response, re.I)
            if mweight:
                try:
                    result["adjusted_guidance_weight"] = float(mweight.group(1))
                except Exception:
                    result["adjusted_guidance_weight"] = None

        except Exception:
            # keep defaults on any unexpected failure
            pass

        return result
    
    def _generate_guidance_function(self) -> Dict[str, Any]:
        """
        Generate guidance function C_t(x) parameters.
        
        The guidance function biases the search toward regions
        specified in the current hypothesis.
        """
        # Build a guidance parameter dict from the current hypothesis.
        # Return an empty dict if no hypothesis is available so callers
        # can handle the absence of guidance gracefully.
        if getattr(self, "current_hypothesis", None) is None:
            return {}

        return {
            "generation_pattern": getattr(self.current_hypothesis, "generation_pattern", None),
            "load_pattern": getattr(self.current_hypothesis, "load_pattern", None),
            "renewable_pattern": getattr(self.current_hypothesis, "renewable_pattern", None),
            "type": "gaussian_bias",
        }
    def _parse_boundary_adjustment(self, llm_response: str) -> dict:
        """
        Parse LLM response for boundary adjustment.
        Returns a dict with keys: 'analysis', 'adjustments', 'overall_recommendation', 'confidence'.
        """
        import json
        result = {
            "analysis": None,
            "adjustments": [],
            "overall_recommendation": "maintain",
            "confidence": 0.5
        }
        try:
            start_idx = llm_response.find('{')
            end_idx = llm_response.rfind('}') + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = llm_response[start_idx:end_idx]
                data = json.loads(json_str)
                if isinstance(data, dict):
                    result.update({k: data.get(k, result[k]) for k in result})
                return result
        except Exception:
            pass
        return result


class OpenAILLMInterface:
    """
    Real OpenAI GPT-4 LLM interface.
    """
    
    def __init__(self, config: CognitiveAgentConfig, api_key: Optional[str] = None):
        self.config = config
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("openai package required. Install via `pip install openai`") from exc
        
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model = "gpt-4"
    
    def query(self, prompt: str) -> str:
        """Query OpenAI GPT with the prompt"""
        print("\n🤖 Querying OpenAI GPT...")
        
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.7,
             messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt}
                ]
            }]
        )
        
        content = response.choices[0].message.content

        # Extract textual content from the HF response and return as string
        def _extract_text(resp):
            try:
                # dict-like response
                if isinstance(resp, dict):
                    choices = resp.get('choices') or []
                    if choices:
                        first = choices[0]
                        msg = first.get('message') or first
                        if isinstance(msg, dict):
                            content_field = msg.get('content') or msg.get('text')
                            if isinstance(content_field, str):
                                return content_field
                            if isinstance(content_field, list):
                                parts = []
                                for seg in content_field:
                                    if isinstance(seg, dict):
                                        parts.append(seg.get('text','') or seg.get('content',''))
                                    elif isinstance(seg, str):
                                        parts.append(seg)
                                return ''.join(parts)
                    return str(resp)

                # pydantic-like object with .choices
                if hasattr(resp, 'choices'):
                    choices = resp.choices
                    if len(choices) > 0:
                        first = choices[0]
                        msg = getattr(first, 'message', first)
                        content_field = getattr(msg, 'content', None) or getattr(msg, 'text', None)
                        if isinstance(content_field, str):
                            return content_field
                        if isinstance(content_field, list):
                            parts = []
                            for seg in content_field:
                                if isinstance(seg, dict):
                                    parts.append(seg.get('text','') or seg.get('content',''))
                                elif isinstance(seg, str):
                                    parts.append(seg)
                                else:
                                    parts.append(str(seg))
                            return ''.join(parts)
                    return str(resp)

                return str(resp)
            except Exception:
                return str(resp)

        text = _extract_text(content)
        print("✓ Received response from GPT-4\n")
        return text


class HuggingFaceLLMInterface:
    """
    Local GPT-2 LLM interface using HuggingFace transformers.
    """
    
    def __init__(self, config: CognitiveAgentConfig, model_name: str = "DeepSeek-V3.2"):
        self.config = config
        self.model_name = model_name.strip()

        
        #self.client = InferenceClient(api_key= os.environ["HUGGINGFACE_API_KEY"])
        self.client = OpenAI(api_key= os.environ["SILICONFLOW_API_KEY"], base_url="https://api.siliconflow.com/v1")
        self.inference_model = model_name
        print(f"Using Hugging Face Inference API for model: {self.inference_model}")
        return


    def query(self, prompt: str) -> str:
        # Inference API mode

        try:
            print(f"\n🤖 Querying HF Inference API model {self.inference_model}...")
            # Compose a message payload compatible with the HF chat completions API
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt}
                ]
            }]

            response = self.client.chat.completions.create(
                model=self.inference_model,
                messages=messages,
                temperature=self.config.llm_temperature,
                max_tokens=self.config.llm_max_tokens,
                top_p= self.config.llm_top_p,
                seed=getattr(self.config, "llm_seed", None),
                n= self.config.llm_n
            )

            # Extract textual content from the HF response and return as string
            def _extract_text(resp):
                try:
                    # dict-like response
                    if isinstance(resp, dict):
                        choices = resp.get('choices') or []
                        if choices:
                            first = choices[0]
                            msg = first.get('message') or first
                            if isinstance(msg, dict):
                                content_field = msg.get('content') or msg.get('text')
                                if isinstance(content_field, str):
                                    return content_field
                                if isinstance(content_field, list):
                                    parts = []
                                    for seg in content_field:
                                        if isinstance(seg, dict):
                                            parts.append(seg.get('text','') or seg.get('content',''))
                                        elif isinstance(seg, str):
                                            parts.append(seg)
                                    return ''.join(parts)
                        return str(resp)

                    # pydantic-like object with .choices
                    if hasattr(resp, 'choices'):
                        choices = resp.choices
                        if len(choices) > 0:
                            first = choices[0]
                            msg = getattr(first, 'message', first)
                            content_field = getattr(msg, 'content', None) or getattr(msg, 'text', None)
                            if isinstance(content_field, str):
                                return content_field
                            if isinstance(content_field, list):
                                parts = []
                                for seg in content_field:
                                    if isinstance(seg, dict):
                                        parts.append(seg.get('text','') or seg.get('content',''))
                                    elif isinstance(seg, str):
                                        parts.append(seg)
                                    else:
                                        parts.append(str(seg))
                                return ''.join(parts)
                        return str(resp)

                    return str(resp)
                except Exception:
                    return str(resp)

            text = _extract_text(response)
            print("✓ Received response from HF Inference API\n")
            return text
        except Exception as e:
            print(f"❌ HF Inference API call failed: {e}")

    
