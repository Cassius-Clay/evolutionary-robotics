from pyrosim.neuron  import NEURON

from pyrosim.synapse import SYNAPSE

class NEURAL_NETWORK: 

    def __init__(self,nndfFileName):

        self.neurons = {}

        self.synapses = {}

        f = open(nndfFileName,"r")

        for line in f.readlines():

            self.Digest(line)

        f.close()

        self.incoming = {name: [] for name in self.neurons}
        for (source, target), synapse in self.synapses.items():
            if source not in self.neurons or target not in self.neurons:
                raise ValueError(f"Unknown neuron in synapse {source} → {target}")
            if self.neurons[target].Is_Sensor_Neuron():
                raise ValueError(f"Sensor neuron {target} receives its value from a link")
            self.incoming[target].append((source, synapse.Get_Weight()))

    def Print(self):

        self.Print_Sensor_Neuron_Values()

        self.Print_Hidden_Neuron_Values()

        self.Print_Motor_Neuron_Values()

        print("")

    def Update(self, sensor_values, probe_angle=None):
        for neuron in self.neurons.values():
            if neuron.Is_Sensor_Neuron():
                neuron.Set_Value(sensor_values[neuron.Get_Link_Name()])

        # All destinations read the same snapshot of senses and prior outputs.
        values = {name: neuron.Get_Value() for name, neuron in self.neurons.items()}
        for name, neuron in self.neurons.items():
            if neuron.Is_Sensor_Neuron():
                continue
            if neuron.Is_Motor_Neuron() and probe_angle is not None:
                neuron.Set_Value(probe_angle)
            else:
                neuron.Set_Value(sum(values[source] * weight for source, weight in self.incoming[name]))
                neuron.Threshold()

    def Motor_Targets(self):
        return {
            neuron.Get_Joint_Name(): neuron.Get_Value()
            for neuron in self.neurons.values()
            if neuron.Is_Motor_Neuron()
        }

# ---------------- Private methods --------------------------------------

    def Add_Neuron_According_To(self,line):

        neuron = NEURON(line)

        self.neurons[ neuron.Get_Name() ] = neuron

    def Add_Synapse_According_To(self,line):

        synapse = SYNAPSE(line)

        sourceNeuronName = synapse.Get_Source_Neuron_Name()

        targetNeuronName = synapse.Get_Target_Neuron_Name()

        self.synapses[sourceNeuronName , targetNeuronName] = synapse

    def Digest(self,line):

        if self.Line_Contains_Neuron_Definition(line):

            self.Add_Neuron_According_To(line)

        if self.Line_Contains_Synapse_Definition(line):

            self.Add_Synapse_According_To(line)

    def Line_Contains_Neuron_Definition(self,line):

        return "neuron" in line

    def Line_Contains_Synapse_Definition(self,line):

        return "synapse" in line

    def Print_Sensor_Neuron_Values(self):

        print("sensor neuron values: " , end = "" )

        for neuronName in sorted(self.neurons):

            if self.neurons[neuronName].Is_Sensor_Neuron():

                self.neurons[neuronName].Print()

        print("")

    def Print_Hidden_Neuron_Values(self):

        print("hidden neuron values: " , end = "" )

        for neuronName in sorted(self.neurons):

            if self.neurons[neuronName].Is_Hidden_Neuron():

                self.neurons[neuronName].Print()

        print("")

    def Print_Motor_Neuron_Values(self):

        print("motor neuron values: " , end = "" )

        for neuronName in sorted(self.neurons):

            if self.neurons[neuronName].Is_Motor_Neuron():

                self.neurons[neuronName].Print()

        print("")
