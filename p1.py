from gpkit import VectorVariable, Variable, Model, units
import re
import math
import sys
from collections import defaultdict


# --- Constants ---
FLOAT_TOLERANCE = 1e-3
PARASITIC_DELAY_INV = 1.0
C_UNIT_CAP = 3.0
MAX_INPUT_CAP_CONSTRAINT = 50.0
DEFAULT_FIXED_OUTPUT_LOAD_CAP = 1000.0
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0

# -----------------------------------------------------------------------------
# Verilog Netlist Parser
# -----------------------------------------------------------------------------
class DAG:
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverseGraph = defaultdict(list)
        self.gates = {}
        self.wireToDrivingGateMap = {}
        self.wireFanoutGatesMap = defaultdict(list)
        self.primaryInputs = []
        self.primaryOutputs = []
        self.wireNodes = set()
        self.piFanoutGates = defaultdict(list)

    def addGate(self, gateType, instanceName, outputWire, inputWires):
        gateTypeLower = gateType.lower()
        if gateTypeLower == "inverter": gateTypeLower = "inv"
        elif gateTypeLower == "buffer": gateTypeLower = "buf"

        self.gates[instanceName] = {
            'type': gateTypeLower, 'numInputs': len(inputWires),
            'output': outputWire, 'inputs': inputWires
        }
        self.wireNodes.add(outputWire)
        self.wireNodes.update(inputWires)
        self.wireToDrivingGateMap[outputWire] = instanceName

        for inputWire in inputWires:
            if inputWire in self.wireToDrivingGateMap:
                sourceGateInstance = self.wireToDrivingGateMap[inputWire]
                self.graph[sourceGateInstance].append(instanceName)
                self.reverseGraph[instanceName].append(sourceGateInstance)
            elif inputWire in self.primaryInputs:
                 self.piFanoutGates[inputWire].append(instanceName)
            self.wireFanoutGatesMap[inputWire].append(instanceName)

def parseVerilogNetlist(filePath):
    circuitDag = DAG()
    try:
        with open(filePath, 'r') as file:
            lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
        content = "\n".join(lines)

        re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL) # Module match not used

        inputMatch = re.search(r'input\s+(.*?);', content, re.DOTALL)
        if inputMatch:
            inputString = inputMatch.group(1).replace('\n', '').replace(' ', '')
            circuitDag.primaryInputs = [inp.strip() for inp in inputString.split(',') if inp.strip()]
            circuitDag.wireNodes.update(circuitDag.primaryInputs)

        outputMatch = re.search(r'output\s+(.*?);', content, re.DOTALL)
        if outputMatch:
            outputString = outputMatch.group(1).replace('\n', '').replace(' ', '')
            circuitDag.primaryOutputs = [out.strip() for out in outputString.split(',') if out.strip()]
            circuitDag.wireNodes.update(circuitDag.primaryOutputs)

        wireMatch = re.search(r'wire\s+(.*?);', content, re.DOTALL)
        if wireMatch:
             wireString = wireMatch.group(1).replace('\n', '').replace(' ', '')
             declaredWires = {w.strip() for w in wireString.split(',') if w.strip()}
             circuitDag.wireNodes.update(declaredWires)

        gatePattern = re.compile(r'^\s*(\w+)\s+(\w+)\s*\((.*?)\);', re.IGNORECASE | re.MULTILINE)
        gatesFoundCount = 0
        for match in gatePattern.finditer(content):
            gateType = match.group(1).lower()
            if gateType in ['module', 'input', 'output', 'wire', 'endmodule']: continue
            instanceName = match.group(2)
            portsString = match.group(3).replace('\n', '').strip()
            ports = [p.strip() for p in portsString.split(',') if p.strip()]
            if not ports: continue
            outputWire = ports[0]
            inputWires = ports[1:]

            if not inputWires and gateType in ['inv', 'buf', 'not', 'buffer']:
                 if len(ports) == 2: outputWire, inputWires = ports[0], [ports[1]]
                 else: continue
            elif not inputWires: continue

            circuitDag.addGate(gateType, instanceName, outputWire, inputWires)
            gatesFoundCount += 1

        circuitDag.wireNodes.update(circuitDag.primaryInputs)
        circuitDag.wireNodes.update(circuitDag.primaryOutputs)

        if gatesFoundCount == 0 and not circuitDag.gates: return None # Keep basic validity check
        return circuitDag

    except FileNotFoundError: return None
    except Exception as e:
        # print(f"Error parsing Verilog file: {e}") # Optionally keep minimal error prints
        return None

# -----------------------------------------------------------------------------
# Logical Effort Model Functions
# -----------------------------------------------------------------------------
def getGateParasiticDelay(gateType, numInputs):
    gateType = gateType.lower()
    if gateType in ["inv", "buf", "not", "buffer"]: return 1.0 * PARASITIC_DELAY_INV
    if gateType == "nand": return numInputs * PARASITIC_DELAY_INV
    if gateType == "nor": return numInputs * PARASITIC_DELAY_INV
    if gateType == "xor": return 4.0 * PARASITIC_DELAY_INV
    if gateType == "xnor": return 4.0 * PARASITIC_DELAY_INV
    if gateType == "and": return (numInputs + 1) * PARASITIC_DELAY_INV
    if gateType == "or": return (numInputs + 1) * PARASITIC_DELAY_INV
    return 1.0 * PARASITIC_DELAY_INV

def getGateLogicalEffort(gateType, numInputs):
    gateType = gateType.lower()
    if numInputs <= 0: return 1.0
    if gateType in ["inv", "buf", "not", "buffer"]: return 1.0
    if gateType == "nand": return (numInputs + 2.0) / 3.0
    if gateType == "nor": return (2.0 * numInputs + 1.0) / 3.0
    if gateType == "xor": return 4.0
    if gateType == "xnor": return 4.0
    if gateType == "and": return ((numInputs + 2.0) / 3.0) * 1.0
    if gateType == "or": return ((2.0 * numInputs + 1.0) / 3.0) * 1.0
    return 1.0

def getGateInputCapacitanceFactor(gateType, numInputs):
    return getGateLogicalEffort(gateType, numInputs)


# -----------------------------------------------------------------------------
# GP Formulation Functions
# -----------------------------------------------------------------------------
def setupGpVariablesAndConstraints(circuitDag, fixedOutputLoadCap, targetDelaySpec=None):
    if not circuitDag or not circuitDag.gates: return None, None, None, None, None, None

    gateSizeVarsMap = {name: cp.Variable(pos=True, name=f's_{name}') for name in circuitDag.gates}
    arrivalTimeVarsMap = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in circuitDag.wireNodes if wire not in circuitDag.primaryInputs}
    maxDelayVar = cp.Variable(pos=True, name='T_circuit_max')
    parasiticDelayMap = {}
    logicalEffortMap = {}
    for name, info in circuitDag.gates.items():
         parasiticDelayMap[name] = getGateParasiticDelay(info['type'], info['numInputs'])
         logicalEffortMap[name] = getGateLogicalEffort(info['type'], info['numInputs'])

    constraints = []
    for gateName, gateInfo in circuitDag.gates.items():
        outputWire = gateInfo['output']
        if outputWire not in arrivalTimeVarsMap: continue
        gateSizeVar = gateSizeVarsMap[gateName]
        loadTermsList = []
        for fanoutGateName in circuitDag.wireFanoutGatesMap.get(outputWire, []):
             if fanoutGateName in gateSizeVarsMap:
                 fanoutSizeVar = gateSizeVarsMap[fanoutGateName]
                 fanoutLogicalEffort = logicalEffortMap[fanoutGateName]
                 loadTermsList.append(fanoutLogicalEffort * fanoutSizeVar)
        if outputWire in circuitDag.primaryOutputs: loadTermsList.append(fixedOutputLoadCap)

        effectiveLoadCapVar = cp.sum(loadTermsList) if loadTermsList else C_UNIT_CAP
        gateDelayVar = parasiticDelayMap[gateName] + (1/gateSizeVar) * effectiveLoadCapVar

        inputArrivalTimeVarsList = []
        hasPiInputFlag = False
        for inputWire in gateInfo['inputs']:
            if inputWire in circuitDag.primaryInputs: hasPiInputFlag = True
            elif inputWire in arrivalTimeVarsMap: inputArrivalTimeVarsList.append(arrivalTimeVarsMap[inputWire])

        outputArrivalTimeVar = arrivalTimeVarsMap[outputWire]
        if not inputArrivalTimeVarsList: constraints.append(gateDelayVar <= outputArrivalTimeVar)
        else:
            for inputArrivalTimeVar in inputArrivalTimeVarsList:
                constraints.append(inputArrivalTimeVar + gateDelayVar <= outputArrivalTimeVar)
            if hasPiInputFlag: constraints.append(gateDelayVar <= outputArrivalTimeVar)

    poConstraintsAddedCount = 0
    if not circuitDag.primaryOutputs: return None, None, None, None, None, None # Keep check
    for poWire in circuitDag.primaryOutputs:
         if poWire in arrivalTimeVarsMap:
             constraints.append(arrivalTimeVarsMap[poWire] <= maxDelayVar)
             poConstraintsAddedCount += 1
    if poConstraintsAddedCount == 0: return None, None, None, None, None, None # Keep check

    if targetDelaySpec is not None: constraints.append(maxDelayVar <= targetDelaySpec)

    if not gateSizeVarsMap: return None, None, None, None, None, None # Keep check
    for gateSizeVar in gateSizeVarsMap.values():
        constraints.extend([gateSizeVar >= MIN_GATE_SIZE, gateSizeVar <= MAX_GATE_SIZE])

    for piWire in circuitDag.primaryInputs:
        piLoadTermsList = []
        for gateInstanceName in circuitDag.piFanoutGates.get(piWire, []):
            if gateInstanceName in gateSizeVarsMap:
                instanceSizeVar = gateSizeVarsMap[gateInstanceName]
                instanceLogicalEffort = logicalEffortMap[gateInstanceName]
                piLoadTermsList.append(instanceLogicalEffort * instanceSizeVar)
        if piLoadTermsList:
            totalPiCapVar = cp.sum(piLoadTermsList)
            constraints.append(totalPiCapVar <= MAX_INPUT_CAP_CONSTRAINT)

    if not constraints: return None, None, None, None, None, None # Keep check
    return gateSizeVarsMap, arrivalTimeVarsMap, maxDelayVar, constraints, parasiticDelayMap, logicalEffortMap