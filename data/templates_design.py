#!/usr/bin/env python3
"""Prompt and answer templates for the protein-conditioned molecular-design task.

The bank is keyed by which constraints a record carries, because the phrasing
depends on it:

    (has molecular weight, has fragment, number of functional groups)

Placeholders are `{protein}`, `{affinity}`, `{mw}`, `{fragment}` and `{fg0}`,
`{fg1}`, ... `{mw}` and `{affinity}` are substituted as plain `str()` of the
float, so a weight of 500 renders as `500.0`.

As in `templates.py`, treat the strings as fixed: they are the task definition.
"""

from typing import Dict, List, Tuple

Template = Tuple[str, str]

# (has_mw, has_fragment, n_functional_groups) -> [(prompt, answer), ...]
DESIGN: Dict[Tuple[bool, bool, int], List[Template]] = {
    (False, False, 1): [
        (
            "Create a {fg0}-bearing molecule that targets {protein} with binding affinity of {affinity} pIC50.",
            "Molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a molecule with {fg0} group targeting {protein}, achieving {affinity} pIC50.",
            "Final molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a {fg0}-containing molecule that binds {protein} with pIC50 = {affinity}.",
            "Result: <smiles>{smiles}</smiles>",
        ),
        (
            "Generate a molecule with {fg0} group that binds to {protein} at pIC50 {affinity}.",
            "Answer: <smiles>{smiles}</smiles>",
        ),
        (
            "I need a {fg0} functional group in a molecule binding {protein} at pIC50 {affinity}.",
            "Designed structure: <smiles>{smiles}</smiles>",
        ),
    ],
    (False, False, 2): [
        (
            "Build a molecule for protein {protein}, binding affinity {affinity} pIC50, featuring {fg0} and {fg1}.",
            "Created molecule: <smiles>{smiles}</smiles>",
        ),
        # Filed here, not under four groups, where it was used for 263 of the
        # 40,672 published training rows that carry functional groups (0.6%).
        # Those prompts name two groups while their `desired_properties` list
        # four, so the design reward checked two constraints the prompt never
        # stated. The benchmark set is unaffected (0 of 10,000).
        (
            "Required: molecule for {protein} at {affinity} pIC50 with {fg0} and {fg1} functionalities.",
            "Fulfilled requirement: <smiles>{smiles}</smiles>",
        ),
        (
            "For target {protein}, create a molecule with pIC50 {affinity} that has both {fg0} and {fg1} functional groups.",
            "Output: <smiles>{smiles}</smiles>",
        ),
        (
            "Generate structure binding {protein} at {affinity} pIC50, incorporating {fg0} and {fg1} groups.",
            "Structure generated: <smiles>{smiles}</smiles>",
        ),
        (
            "Synthesize a molecule for {protein} with {affinity} pIC50 binding that contains {fg0} and {fg1} moieties.",
            "Generated ligand: <smiles>{smiles}</smiles>",
        ),
    ],
    (False, False, 3): [
        (
            "Amino acid sequence: {protein}. Binding: {affinity} pIC50. Functional groups needed: {fg0}, {fg1}, {fg2}.",
            "Molecular solution: <smiles>{smiles}</smiles>",
        ),
        (
            "Develop a ligand against {protein} (target: {affinity} pIC50) containing {fg0}, {fg1}, and {fg2} moieties.",
            "Result molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Generate a binder for {protein} (pIC50: {affinity}) with these functional groups: {fg0}, {fg1}, {fg2}.",
            "The solution is: <smiles>{smiles}</smiles>",
        ),
        (
            "I need a molecule for protein sequence {protein} with pIC50 {affinity}. It must include {fg0}, {fg1}, and {fg2} groups.",
            "The designed molecule is: <smiles>{smiles}</smiles>",
        ),
        (
            "Please design a molecule for {protein} with {affinity} pIC50 that incorporates {fg0}, {fg1}, and {fg2}.",
            "Generated structure: <smiles>{smiles}</smiles>",
        ),
    ],
    (False, False, 4): [
        (
            "Molecule needed for {protein} with pIC50 {affinity}, must contain {fg0}, {fg1}, {fg2}, {fg3}.",
            "Constructed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Objective: create binder for {protein} at {affinity} pIC50 with functional groups {fg0}, {fg1}, {fg2}, and {fg3}.",
            "Synthesized design: <smiles>{smiles}</smiles>",
        ),
        (
            "Protein sequence: {protein}. Target pIC50: {affinity}. Design a molecule incorporating {fg0}, {fg1}, {fg2}, and {fg3} functional groups.",
            "Solution: <smiles>{smiles}</smiles>",
        ),
        (
            "Sequence: {protein}. Affinity: {affinity} pIC50. Required groups: {fg0}, {fg1}, {fg2}, {fg3}.",
            "Design: <smiles>{smiles}</smiles>",
        ),
        (
            "Target protein is {protein}. Create a {affinity} pIC50 binder with {fg0}, {fg1}, {fg2}, and {fg3} groups.",
            "The answer is: <smiles>{smiles}</smiles>",
        ),
    ],
    (False, True, 0): [
        (
            "Create a molecule binding to {protein} with pIC50 {affinity}. Build the structure around the scaffold {fragment}.",
            "Generated molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a drug candidate for protein {protein} (pIC50: {affinity}) that incorporates {fragment} as a core structure.",
            "Here's the designed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Generate a binder for {protein} with affinity pIC50 = {affinity}. The molecule must contain the fragment {fragment}.",
            "Designed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "I need a ligand for protein {protein} with binding strength pIC50 = {affinity}. Please incorporate the substructure {fragment}.",
            "Here's your ligand: <smiles>{smiles}</smiles>",
        ),
        (
            "Propose a molecule with pIC50 {affinity} against {protein}. Build from the fragment {fragment}.",
            "Proposed structure: <smiles>{smiles}</smiles>",
        ),
        (
            "Proposed a compound targeting protein sequence {protein} (binding affinity: {affinity} pIC50). Use {fragment} as the molecular scaffold.",
            "Proposed compound: <smiles>{smiles}</smiles>",
        ),
    ],
    (False, True, 1): [
        (
            "Create a compound targeting protein sequence {protein} at pIC50 {affinity}. Incorporate {fragment} and add a {fg0} group.",
            "Here's the compound: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a compound for {protein} (pIC50: {affinity}) using the fragment {fragment} as base. Ensure it contains a {fg0} group.",
            "Designed compound: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a molecule for protein {protein} with pIC50 {affinity}. Include the fragment {fragment} and ensure it has a {fg0} group.",
            "Designed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Generate a binder for {protein} (affinity: {affinity} pIC50) built from {fragment} with a {fg0} functional group.",
            "Generated binder: <smiles>{smiles}</smiles>",
        ),
        (
            "Generate a drug candidate targeting protein sequence {protein} with affinity {affinity} pIC50. Incorporate scaffold {fragment} and a {fg0} functional group.",
            "Drug candidate: <smiles>{smiles}</smiles>",
        ),
        (
            "I need a molecule binding to protein {protein} with pIC50 = {affinity}. Build from {fragment} and add a {fg0} functional group.",
            "Here's your molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Propose a ligand for {protein} (binding: {affinity} pIC50) that contains fragment {fragment} and has a {fg0} group.",
            "Proposed ligand: <smiles>{smiles}</smiles>",
        ),
        (
            "Proposed a molecule with pIC50 {affinity} against {protein}. Use scaffold {fragment} and include a {fg0} functional group.",
            "Proposed structure: <smiles>{smiles}</smiles>",
        ),
    ],
    (True, False, 0): [
        (
            "Amino acid sequence {protein} is the target. I need a ligand with pIC50 {affinity} and mass approximately {mw} Da.",
            "The compound is: <smiles>{smiles}</smiles>",
        ),
        (
            "Create a small molecule binder for {protein} with binding affinity {affinity} pIC50 and molecular weight around {mw}.",
            "Proposed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Design parameters: protein {protein}, target affinity {affinity} pIC50, molecular weight constraint {mw} Da.",
            "Solution molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "For the protein sequence {protein}, generate a molecule with {affinity} pIC50 and approximately {mw} daltons.",
            "Design output: <smiles>{smiles}</smiles>",
        ),
        (
            "Generate a small molecule with approximately {mw} daltons molecular weight that targets the protein {protein} with binding affinity pIC50 = {affinity}.",
            "Generated molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "I'm looking for a compound targeting {protein}, affinity {affinity} pIC50, with molecular mass near {mw}.",
            "Here is the structure: <smiles>{smiles}</smiles>",
        ),
        (
            "Sequence {protein} needs a binder at {affinity} pIC50 with molecular weight around {mw} daltons.",
            "Binder molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Synthesize a molecule binding to {protein} with pIC50 = {affinity} and molecular mass of approximately {mw}.",
            "Synthesis result: <smiles>{smiles}</smiles>",
        ),
        (
            "Target protein: {protein}. Desired binding: {affinity} pIC50. Constraint: molecular weight approximately {mw} daltons.",
            "Designed compound: <smiles>{smiles}</smiles>",
        ),
        (
            "Target: {protein}. Requirements: {affinity} pIC50 binding, {mw} daltons molecular weight.",
            "Target molecule: <smiles>{smiles}</smiles>",
        ),
    ],
    (True, False, 1): [
        (
            "Create a ligand targeting {protein} (target affinity: {affinity} pIC50). Requirements: molecular weight ~{mw} Da, contains {fg0}.",
            "Proposed structure: <smiles>{smiles}</smiles>",
        ),
        (
            "Create ligand for {protein} with {affinity} pIC50, molecular weight {mw} Da, containing {fg0}.",
            "Created ligand: <smiles>{smiles}</smiles>",
        ),
        (
            "I need a {fg0}-containing compound for {protein}, pIC50 {affinity}, with MW near {mw} daltons.",
            "Here's the designed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Protein target: {protein}. Affinity goal: {affinity} pIC50. Must include {fg0} and have MW close to {mw}.",
            "Generated compound: <smiles>{smiles}</smiles>",
        ),
        (
            "Task: design molecule for protein {protein} with {affinity} pIC50, containing {fg0}, MW approximately {mw} daltons.",
            "Generated: <smiles>{smiles}</smiles>",
        ),
    ],
    (True, False, 2): [
        (
            "Constraints: target protein {protein}, binding {affinity} pIC50, molecular weight {mw}, functional groups {fg0} and {fg1}.",
            "Resulting molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a molecule that binds to the protein sequence {protein} with a pIC50 of {affinity}. The molecule should have a molecular weight around {mw} Da and contain both {fg0} and {fg1} functional groups.",
            "Here's a molecule that meets your specifications: <smiles>{smiles}</smiles>",
        ),
        (
            "Develop compound for {protein}: pIC50 {affinity}, mass ~{mw}, includes {fg0} and {fg1}.",
            "Developed compound: <smiles>{smiles}</smiles>",
        ),
        (
            "I'm targeting {protein}. Need pIC50 of {affinity}, MW around {mw}, and must have {fg0} plus {fg1} groups.",
            "Proposed compound: <smiles>{smiles}</smiles>",
        ),
        (
            "Protein: {protein}. Binding target: {affinity} pIC50. Please include {fg0} and {fg1} groups and keep MW close to {mw} Da.",
            "Candidate molecule: <smiles>{smiles}</smiles>",
        ),
    ],
    (True, False, 3): [
        (
            "Design challenge: {protein} protein, {affinity} pIC50, {mw} Da mass, functional groups {fg0}, {fg1}, {fg2}.",
            "Challenge solution: <smiles>{smiles}</smiles>",
        ),
        (
            "Develop a ligand for {protein} achieving {affinity} pIC50 with MW ~{mw} and containing {fg0}, {fg1}, {fg2}.",
            "Final structure: <smiles>{smiles}</smiles>",
        ),
        (
            "For protein {protein}, design a {affinity} pIC50 ligand with MW {mw} and groups {fg0}, {fg1}, {fg2}.",
            "Final design: <smiles>{smiles}</smiles>",
        ),
        (
            "For the amino acid sequence {protein}, generate a binder with pIC50 {affinity}, MW around {mw}, featuring {fg0}, {fg1}, and {fg2}.",
            "The molecule satisfying these constraints: <smiles>{smiles}</smiles>",
        ),
        (
            "Targeting {protein} with pIC50 {affinity}. Include {fg0}, {fg1}, {fg2} groups and maintain MW around {mw}.",
            "Optimal structure: <smiles>{smiles}</smiles>",
        ),
    ],
    (True, False, 4): [
        (
            "Generate ligand: target {protein}, affinity {affinity} pIC50, weight {mw} Da, groups {fg0}, {fg1}, {fg2}, {fg3}.",
            "Ligand structure: <smiles>{smiles}</smiles>",
        ),
        (
            "Protein {protein}, pIC50 {affinity}, MW approximately {mw}, functional groups {fg0}, {fg1}, {fg2}, {fg3}.",
            "Complete design: <smiles>{smiles}</smiles>",
        ),
        (
            "Requirements: protein sequence {protein}, pIC50 {affinity}, MW ~{mw} Da, must have {fg0}, {fg1}, {fg2}, and {fg3} groups.",
            "Optimized molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Specifications: {protein} target, {affinity} pIC50, ~{mw} Da, with {fg0}, {fg1}, {fg2}, {fg3} groups.",
            "Designed ligand: <smiles>{smiles}</smiles>",
        ),
        (
            "Target: {protein}. Desired pIC50: {affinity}. Constraints: {mw} Da, must contain {fg0}, {fg1}, {fg2}, {fg3}.",
            "Molecule design: <smiles>{smiles}</smiles>",
        ),
    ],
    (True, True, 0): [
        (
            "Create a compound with molecular weight around {mw} daltons targeting {protein} at pIC50 {affinity}. Use {fragment} as the starting scaffold.",
            "Here's the compound: <smiles>{smiles}</smiles>",
        ),
        (
            "Create a ligand with approximately {mw} daltons molecular weight for {protein} (pIC50 = {affinity}). Use the fragment {fragment} as foundation.",
            "Created ligand: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a drug-like molecule with MW ≈ {mw} Da for {protein} (pIC50: {affinity}). The structure should include {fragment}.",
            "Drug candidate: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a {mw} Da molecule for protein {protein} (pIC50: {affinity}) based on the fragment {fragment}.",
            "Designed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Generate a small molecule (MW: {mw} Da) that binds {protein} with pIC50 = {affinity}. Build around {fragment}.",
            "Generated structure: <smiles>{smiles}</smiles>",
        ),
        (
            "I need a molecule targeting {protein} with pIC50 {affinity}, molecular weight around {mw} Da, containing the scaffold {fragment}.",
            "Here's your molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Propose a {mw} dalton binder for protein sequence {protein} (affinity: {affinity} pIC50) incorporating fragment {fragment}.",
            "Proposed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Proposed a {mw} Da compound for protein {protein} (binding: {affinity} pIC50) that incorporates {fragment}.",
            "Proposed molecule: <smiles>{smiles}</smiles>",
        ),
    ],
    (True, True, 1): [
        (
            "Create a compound with MW ≈ {mw} daltons targeting protein {protein} at pIC50 {affinity}. Use {fragment} as scaffold and add a {fg0} functional group.",
            "Created compound: <smiles>{smiles}</smiles>",
        ),
        (
            "Create a {mw} Da binder for protein sequence {protein} (binding: {affinity} pIC50) that incorporates fragment {fragment} and contains a {fg0} functional group.",
            "Created structure: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a drug-like molecule with approximately {mw} daltons molecular weight for {protein} (pIC50: {affinity}). Build around {fragment} with a {fg0} group.",
            "Drug molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a {mw} Da molecule for {protein} (pIC50: {affinity}) with fragment {fragment} and a {fg0} group.",
            "Designed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Generate a {mw} Da binder for {protein} (affinity: {affinity} pIC50). Build from fragment {fragment} with a {fg0} group.",
            "Generated binder: <smiles>{smiles}</smiles>",
        ),
        (
            "I need a compound (MW: {mw} Da) for protein {protein} with pIC50 {affinity}. Use fragment {fragment} as foundation and add a {fg0} functional group.",
            "Here's the compound: <smiles>{smiles}</smiles>",
        ),
        (
            "Propose a molecule with molecular weight around {mw} Da for protein sequence {protein} (pIC50 = {affinity}). Incorporate {fragment} and ensure it has a {fg0} functional group.",
            "Proposed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Propose a {mw} dalton ligand targeting {protein} with binding affinity {affinity} pIC50. Include scaffold {fragment} and a {fg0} group.",
            "Proposed ligand: <smiles>{smiles}</smiles>",
        ),
    ],
    (True, True, 2): [
        (
            "Create a {mw} Da ligand for {protein} with binding strength pIC50 = {affinity}. Incorporate {fragment}, {fg0}, and {fg1} functional groups.",
            "Created ligand: <smiles>{smiles}</smiles>",
        ),
        (
            "Design a {mw} Da molecule targeting {protein} with pIC50 {affinity}. Use fragment {fragment} and include both {fg0} and {fg1} functional groups.",
            "Designed molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Generate a compound (MW: {mw} daltons) for protein sequence {protein} (affinity: {affinity} pIC50). Build from scaffold {fragment} with {fg0} and {fg1} groups.",
            "Generated compound: <smiles>{smiles}</smiles>",
        ),
        (
            "I need a drug candidate (MW ≈ {mw} Da) for protein sequence {protein} with pIC50 {affinity}. Include fragment {fragment}, a {fg0} group, and a {fg1} group.",
            "Drug candidate: <smiles>{smiles}</smiles>",
        ),
        (
            "Propose a molecule with molecular weight approximately {mw} Da targeting protein {protein} (pIC50: {affinity}). Use fragment {fragment} as base and add {fg0} and {fg1} groups.",
            "Propose molecule: <smiles>{smiles}</smiles>",
        ),
        (
            "Propose a {mw} dalton binder for {protein} (affinity: {affinity} pIC50). Build around scaffold {fragment} with both {fg0} and {fg1} functional groups.",
            "Proposed binder: <smiles>{smiles}</smiles>",
        ),
    ],
}
