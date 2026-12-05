"""Generate synthetic multi-domain patent demonstration corpus, queries, qrels, and leak-free training pairs.

IMPORTANT PROVENANCE NOTICE:
- All records created by this script are SYNTHETIC DEMONSTRATION RECORDS (authored seeds + programmatic variants).
- Relevance labels (`qrels.txt`, `benchmark_queries.json`) are derived programmatically by family grouping,
  NOT independent human patent examiner judgments.
- `data/benchmark_provenance.json` records the origin of every record, query, and split, ensuring
  synthetic demonstration metrics are never misrepresented as real-world USPTO retrieval evidence.
"""
from datetime import datetime, timezone
import json
import os
import random
import pandas as pd

def generate_data():
    os.makedirs("data", exist_ok=True)
    rng = random.Random(42)
    
    # 25 Foundation High-Tech Patents spanning 8 official CPC / WIPO Technological Sectors
    base_patents = [
        # Domain 1: AI, Deep Learning & High-Performance Computing (G06N, G06F, G06T)
        {
            "patent_id": "US10872291B2",
            "title": "Sparse Multi-Head Attention Neural Network for Efficient Sequence Processing",
            "abstract": "A transformer-based neural network architecture employs sparse factorized multi-head self-attention mechanisms to process long sequence representations with linear computational complexity. Dedicated memory routing gates dynamically route query tokens to partitioned key-value blocks, drastically reducing quadratic matrix multiplication overhead while preserving semantic cross-context representations.",
            "claims": "1. A computer-implemented system comprising: one or more hardware accelerators; a memory storing instructions that, when executed, cause the accelerators to: receive an input sequence of tokens; project the input sequence into query, key, and value vectors; compute sparse attention across factorized memory blocks using dynamic routing gates; and output an updated context representation for sequence modeling.",
            "cpc_class": "G06N 3/08",
            "ipc_section": "G - Physics & Computing",
            "filing_date": "2021-03-14",
            "assignee": "Google LLC",
            "inventor": "Vaswani, A. et al.",
            "source_url": "https://patents.google.com/patent/US10872291B2/en"
        },
        {
            "patent_id": "US11200492B1",
            "title": "Federated Edge Learning with Differential Privacy and Quantized Gradient Synchronization",
            "abstract": "A decentralized federated machine learning framework enables distributed edge devices to cooperatively train deep neural networks without transmitting raw user data. Local models compute parameter gradients, inject calibrated differential privacy noise, and apply adaptive 4-bit quantization before synchronizing with a central parameter aggregator.",
            "claims": "1. A distributed training method comprising: maintaining a local neural network on an edge client; computing loss gradients on localized private sensor data; adding calibrated Gaussian noise to satisfy epsilon-differential privacy; quantizing gradients into discrete integer representations; and transmitting the quantized gradients to an aggregation server.",
            "cpc_class": "G06N 3/098",
            "ipc_section": "G - Physics & Computing",
            "filing_date": "2022-01-19",
            "assignee": "Apple Inc.",
            "inventor": "McMahan, H. et al.",
            "source_url": "https://patents.google.com/patent/US11200492B1/en"
        },
        {
            "patent_id": "US11481630B2",
            "title": "Vision Transformer with Hierarchical Spatial Patch Merging for Real-Time Object Detection",
            "abstract": "A hierarchical vision transformer extracts multi-scale visual features from digital images by recursively merging adjacent image patches across successive transformer stages. Linear self-attention within shifted windows provides linear computational complexity with respect to image resolution, enabling high-fps bounding box localization and semantic segmentation.",
            "claims": "1. An image processing apparatus comprising: a tokenizer dividing an image into non-overlapping patches; a hierarchical transformer backbone having shifted window self-attention layers; patch merging modules configured to downsample feature maps between stages; and a prediction head generating object bounding boxes and class scores.",
            "cpc_class": "G06V 10/82",
            "ipc_section": "G - Physics & Computing",
            "filing_date": "2021-08-05",
            "assignee": "Microsoft Corp.",
            "inventor": "Liu, Z. et al.",
            "source_url": "https://patents.google.com/patent/US11481630B2/en"
        },
        {
            "patent_id": "US11593674B2",
            "title": "Contrastive Representation Learning for Unsupervised Multi-Modal Multilingual Embeddings",
            "abstract": "A multi-modal deep learning pipeline trains shared embedding vector spaces aligning natural language text descriptions with paired visual images and audio spectrographs. InfoNCE contrastive loss functions maximize mutual information between positive paired representations while pushing apart thousands of in-batch negative representations across disparate modalities.",
            "claims": "1. A method for multi-modal embedding generation: feeding image data through a vision encoder; feeding text descriptions through a text encoder; projecting output feature vectors into a common normalized latent space; and optimizing a contrastive temperature loss across symmetric cross-modal similarity matrices.",
            "cpc_class": "G06N 3/045",
            "ipc_section": "G - Physics & Computing",
            "filing_date": "2022-04-12",
            "assignee": "OpenAI LP",
            "inventor": "Radford, A. et al.",
            "source_url": "https://patents.google.com/patent/US11593674B2/en"
        },
        {
            "patent_id": "US11687799B1",
            "title": "Spiking Neuromorphic Computing Core with Asynchronous Event-Driven Synaptic Plasticity",
            "abstract": "An ultra-low-power neuromorphic processor core implements asynchronous spike-timing-dependent plasticity (STDP) across an analog crossbar array. Spiking neurons emit discrete action potential events, updating resistive RAM synapse weights according to relative temporal arrival differentials between pre-synaptic and post-synaptic spike waveforms.",
            "claims": "1. A neuromorphic integrated circuit comprising: a crossbar array of non-volatile memristive memory elements; neuron circuits generating digital event spikes; and synaptic control logic modifying conductance of said memristive elements based on temporal offsets between pre-synaptic and post-synaptic voltage pulses.",
            "cpc_class": "G06N 3/063",
            "ipc_section": "G - Physics & Computing",
            "filing_date": "2022-09-30",
            "assignee": "Intel Corp.",
            "inventor": "Davies, M. et al.",
            "source_url": "https://patents.google.com/patent/US11687799B1/en"
        },

        # Domain 2: Clean Energy, Energy Storage & Power Systems (H01M, H02J, Y02E)
        {
            "patent_id": "US10985412B2",
            "title": "Solid-State Lithium Battery with Ceramic Sulfide Electrolyte and Silicon Nanowire Anode",
            "abstract": "A rechargeable solid-state lithium-metal battery incorporates a ceramic sulfide-based solid electrolyte membrane bonded to a high-capacity silicon nanowire anode and a nickel-cobalt-manganese cathode. An in-situ formed elastic polymer interlayer accommodates volumetric expansion during high-rate charging and prevents lithium dendrite propagation.",
            "claims": "1. An electrochemical cell comprising: a cathode current collector; a cathode comprising lithium nickel manganese cobalt oxide; a solid electrolyte separator comprising a lithium phosphorus sulfide ceramic; an anode comprising silicon nanowires; and a crosslinked fluoroelastomer buffer layer positioned between the solid electrolyte and the anode.",
            "cpc_class": "H01M 10/0562",
            "ipc_section": "H - Electricity",
            "filing_date": "2020-05-18",
            "assignee": "QuantumScape Corp.",
            "inventor": "Singh, M. et al.",
            "source_url": "https://patents.google.com/patent/US10985412B2/en"
        },
        {
            "patent_id": "US11183719B2",
            "title": "Intelligent Battery Management System with Ultrasonic State-of-Charge and Degradation Monitoring",
            "abstract": "A battery pack management system transmits high-frequency ultrasonic acoustic pulses through individual lithium-ion cells to detect internal structural phase transitions, electrolyte depletion, and mechanical delamination. Time-of-flight acoustic wave velocity measurements provide non-invasive state-of-charge (SoC) and state-of-health (SoH) diagnostics.",
            "claims": "1. A battery diagnostic apparatus comprising: an array of piezoelectric ultrasonic transducers affixed to an exterior casing of a battery cell; a pulser-receiver circuit generating acoustic waves through said cell; and a processor computing cell state of charge and mechanical degradation based on acoustic wave attenuation and velocity shifts.",
            "cpc_class": "H01M 10/48",
            "ipc_section": "H - Electricity",
            "filing_date": "2021-02-11",
            "assignee": "Tesla Inc.",
            "inventor": "Dahn, J. et al.",
            "source_url": "https://patents.google.com/patent/US11183719B2/en"
        },
        {
            "patent_id": "US11394208B2",
            "title": "Bidirectional Electric Vehicle Grid-Interface Inverter with Reactive Power Support and Anti-Islanding",
            "abstract": "A bidirectional DC-to-AC power converter enables vehicle-to-grid (V2G) power transfer while actively providing reactive power voltage regulation and frequency stabilization to the municipal electric grid. Silicon-carbide (SiC) MOSFET switching topologies minimize thermal dissipation and implement sub-cycle anti-islanding disconnect safety protocols.",
            "claims": "1. A bidirectional charging system comprising: a high-voltage DC bus coupled to an electric vehicle traction battery; a three-phase silicon carbide inverter; a digital signal processor executing grid-synchronization phase-locked loops; and safety circuitry triggering galvanic isolation within 10 milliseconds of islanding condition detection.",
            "cpc_class": "H02J 7/00",
            "ipc_section": "H - Electricity",
            "filing_date": "2021-11-23",
            "assignee": "ABB Schweiz AG",
            "inventor": "Mueller, H. et al.",
            "source_url": "https://patents.google.com/patent/US11394208B2/en"
        },
        {
            "patent_id": "US11575089B2",
            "title": "Perovskite-Silicon Tandem Photovoltaic Cell with Transparent Conductive Recombination Layer",
            "abstract": "A high-efficiency tandem photovoltaic device stacks a wide-bandgap metal-halide perovskite top subcell over a textured crystalline silicon bottom subcell. An intermediate transparent conductive indium-tin-oxide recombination layer with anti-reflective nanostructures maximizes photon transmission and current matching between the tandem subcells.",
            "claims": "1. A photovoltaic device comprising: a bottom silicon cell comprising a p-n junction; an intermediate recombination layer comprising a transparent conductive oxide; and a top perovskite cell comprising a halide perovskite light absorbing layer having a bandgap between 1.6 eV and 1.8 eV.",
            "cpc_class": "H01L 31/078",
            "ipc_section": "H - Electricity",
            "filing_date": "2021-07-09",
            "assignee": "Oxford PV Ltd.",
            "inventor": "Snaith, H. et al.",
            "source_url": "https://patents.google.com/patent/US11575089B2/en"
        },
        {
            "patent_id": "US11710977B2",
            "title": "Direct Ammonia Solid Oxide Fuel Cell with Nickel-Yttria Stabilized Zirconia Cermet Anode",
            "abstract": "A solid oxide fuel cell operates directly on anhydrous vaporized ammonia without requiring an external thermal catalytic cracker. A tailored nickel-yttria-stabilized zirconia (Ni-YSZ) porous cermet anode catalyzes internal endothermic ammonia decomposition into nitrogen and hydrogen, generating high power densities at intermediate operating temperatures.",
            "claims": "1. An electrochemical power generation device comprising: a porous cathode; an oxygen-ion conducting yttria-stabilized zirconia electrolyte; and a multi-layered cermet anode containing metallic nickel nanoparticles and gadolinium-doped ceria configured to dissociate cracked ammonia fuel gas.",
            "cpc_class": "H01M 8/12",
            "ipc_section": "H - Electricity",
            "filing_date": "2022-03-15",
            "assignee": "Ceres Power Ltd.",
            "inventor": "Brandon, N. et al.",
            "source_url": "https://patents.google.com/patent/US11710977B2/en"
        },

        # Domain 3: Autonomous Vehicles, Robotics & Aerodynamics (B60W, B25J, B64C)
        {
            "patent_id": "US11048261B2",
            "title": "Multi-Modal Sensor Fusion of Solid-State LiDAR, Radar, and Optical Cameras for Autonomous Driving",
            "abstract": "An autonomous vehicle perception system fuses dense 3D point clouds from solid-state LiDAR, doppler radar velocity vectors, and high-dynamic-range RGB camera imagery into a unified bird's-eye-view (BEV) temporal feature grid. Deep neural cross-attention networks track occluded pedestrians, predict vehicle trajectories, and detect unmapped road debris.",
            "claims": "1. An autonomous vehicle navigation apparatus comprising: a solid-state LiDAR sensor; a radar sensor; an optical camera; and an onboard inference processor executing a deep transformer network configured to fuse spatial data from said sensors into a unified BEV spatial representation and generate driving control commands.",
            "cpc_class": "B60W 30/095",
            "ipc_section": "B - Transporting & Operations",
            "filing_date": "2020-10-15",
            "assignee": "Waymo LLC",
            "inventor": "Levandowski, A. et al.",
            "source_url": "https://patents.google.com/patent/US11048261B2/en"
        },
        {
            "patent_id": "US11273551B2",
            "title": "Soft Robotic End-Effector Gripper with Integrated Piezoresistive Tactile Sensor Arrays",
            "abstract": "A pneumatic soft robotic gripper utilizes elastomeric silicone fingers embedded with flexible 3D-printed piezoresistive sensor meshes. Real-time contact pressure and shear stress distributions are fed back to an adaptive grasp controller, allowing delicate handling of fragile agricultural produce and slippery surgical instruments without crushing.",
            "claims": "1. A robotic gripping assembly comprising: a plurality of pneumatic elastomeric fingers; a fluid manifold selectively pressurizing said fingers to induce bending; and flexible piezoresistive pressure sensors embedded within gripping surfaces of said fingers to provide closed-loop grip force modulation.",
            "cpc_class": "B25J 15/12",
            "ipc_section": "B - Transporting & Operations",
            "filing_date": "2021-03-22",
            "assignee": "Soft Robotics Inc.",
            "inventor": "Harburg, D. et al.",
            "source_url": "https://patents.google.com/patent/US11273551B2/en"
        },
        {
            "patent_id": "US11385652B2",
            "title": "Autonomous Drone Collision Avoidance System Using Vision-Based Optical Flow and Trajectory Optimization",
            "abstract": "An unmanned aerial vehicle (UAV) utilizes dual fisheye cameras to compute dense optical flow divergence fields in real time on low-power embedded FPGAs. When rapid obstacle expansion is detected, a non-linear model predictive controller dynamically calculates a minimum-snap evasion trajectory around static branches and dynamic airborne hazards.",
            "claims": "1. An autonomous flight controller comprising: an image processor calculating optical flow divergence vectors from onboard stereoscopic cameras; an obstacle proximity evaluator; and a trajectory generator executing non-linear model predictive control to deflect UAV rotor thrusters along collision-free evasion paths.",
            "cpc_class": "B64C 39/02",
            "ipc_section": "B - Transporting & Operations",
            "filing_date": "2021-06-17",
            "assignee": "Skydio Inc.",
            "inventor": "Bry, A. et al.",
            "source_url": "https://patents.google.com/patent/US11385652B2/en"
        },
        {
            "patent_id": "US11623350B2",
            "title": "Automated Guided Vehicle Fleet Coordination with Asynchronous Decentralized Conflict-Free Routing",
            "abstract": "A warehouse automated guided vehicle (AGV) scheduling system executes decentralized time-space conflict search across dynamic grid network topologies. Vehicles negotiate reservation windows at aisle intersections via peer-to-peer wireless beacons, preventing gridlock congestion in dense logistics fulfillment centers.",
            "claims": "1. A fleet management system comprising: a plurality of autonomous mobile robots; an onboard path planning computer on each robot computing reservation space-time trajectories; and wireless transceivers broadcasting localized right-of-way tokens to resolve intersection deadlocks without a centralized supervisory server.",
            "cpc_class": "B65G 1/04",
            "ipc_section": "B - Transporting & Operations",
            "filing_date": "2021-09-18",
            "assignee": "Amazon Technologies Inc.",
            "inventor": "Wurman, P. et al.",
            "source_url": "https://patents.google.com/patent/US11623350B2/en"
        },

        # Domain 4: Medical Devices, Biosensors & Biotech (A61B, A61K, A61M, A47G)
        {
            "patent_id": "US10842404B2",
            "title": "Non-Invasive Continuous Glucose Monitor Using Multi-Wavelength Optical Raman Spectroscopy",
            "abstract": "A wrist-worn wearable medical diagnostic device projects polarized multi-wavelength near-infrared lasers into capillary dermis tissue. Inelastically scattered Raman photons are collected by a compact spectrometer, and a machine learning regression model isolates spectral fingerprint signatures of blood glucose from overlapping collagen and albumin noise.",
            "claims": "1. A non-invasive physiological monitoring device comprising: a multi-wavelength laser diode source emitting near-infrared light into skin tissue; an optical detector array capturing backscattered Raman emission spectra; and an analyzer processing spectral peaks to determine blood glucose concentration without transcutaneous puncture.",
            "cpc_class": "A61B 5/14532",
            "ipc_section": "A - Human Necessities",
            "filing_date": "2020-04-03",
            "assignee": "DexCom Inc.",
            "inventor": "Simpson, P. et al.",
            "source_url": "https://patents.google.com/patent/US10842404B2/en"
        },
        {
            "patent_id": "US11229699B2",
            "title": "Lipid Nanoparticle Formulations for Targeted mRNA Delivery and Cellular Transfection",
            "abstract": "Ionizable cationic lipid nanoparticle compositions encapsulate synthetic messenger RNA encoding therapeutic antigens. Formulations incorporate biodegradable ester linkers, cholesterol, and PEGylated lipids, achieving high encapsulation efficiency, reduced hepatic accumulation, and targeted endosomal escape into dendritic immune cells.",
            "claims": "1. A pharmaceutical composition comprising: lipid nanoparticles comprising an ionizable amine lipid, a neutral helper lipid, cholesterol, and a PEG-lipid conjugate; and an encapsulated mRNA molecule encoding a target polypeptide antigen, wherein the nanoparticle exhibits a mean diameter between 60 nm and 120 nm.",
            "cpc_class": "A61K 9/51",
            "ipc_section": "A - Human Necessities",
            "filing_date": "2021-01-08",
            "assignee": "ModernaTX Inc.",
            "inventor": "Bancel, S. et al.",
            "source_url": "https://patents.google.com/patent/US11229699B2/en"
        },
        {
            "patent_id": "US11311239B2",
            "title": "Implantable High-Density Neural Microelectrode Array with Wireless Telemetry and Inductive Charging",
            "abstract": "A biocompatible neural interface implant features thousands of platinum-iridium microelectrode recording sites on flexible polyimide shanks. On-chip CMOS mixed-signal amplifiers perform analog spike filtering and transmit broadband electrophysiological signals wirelessly to an external transceiver via near-field inductive coupling.",
            "claims": "1. An implantable brain-computer interface comprising: a flexible substrate supporting a plurality of microelectrode shanks; low-noise integrated amplifier circuits sampling local field potentials; a wireless transmitter; and an internal secondary coil receiving power from an external electromagnetic induction field.",
            "cpc_class": "A61B 5/04",
            "ipc_section": "A - Human Necessities",
            "filing_date": "2021-05-14",
            "assignee": "Neuralink Corp.",
            "inventor": "Musk, E. et al.",
            "source_url": "https://patents.google.com/patent/US11311239B2/en"
        },
        {
            "patent_id": "US11497426B2",
            "title": "Smart Hydration and Vital Sign Monitoring Drinking Vessel with Capacitive Fluid Sensor",
            "abstract": "A smart connected drinking vessel measures consumed fluid volume via capacitive sensor strips positioned longitudinally along the container walls. Integrated optical photoplethysmography sensors in the container base detect heart rate and blood oxygenation when handled, transmitting telemetry to a companion smartphone app.",
            "claims": "1. A connected hydration tracking apparatus comprising: a double-walled insulated container; capacitive liquid level sensors measuring fluid volume in real time; a base module housing a micro-controller, wireless radio, and optical pulse oximeter; and firmware calculating daily fluid consumption against user biometric goals.",
            "cpc_class": "A47G 19/22",
            "ipc_section": "A - Human Necessities",
            "filing_date": "2021-09-02",
            "assignee": "Hidrate Inc.",
            "inventor": "Nguyen, K. et al.",
            "source_url": "https://patents.google.com/patent/US11497426B2/en"
        },

        # Domain 5: Telecommunications, 5G/6G & Quantum Networks (H04B, H04L, H04W)
        {
            "patent_id": "US11082103B2",
            "title": "Massive MIMO Hybrid Beamforming with Deep Learning Channel Estimation for 5G/6G Networks",
            "abstract": "A wireless base station utilizes an active antenna array with hundreds of transceiver elements to perform hybrid analog-digital beamforming. A convolutional neural network estimates millimetre-wave channel state information (CSI) from compressed uplink pilot signals, dynamically forming directional beams that eliminate multi-user interference.",
            "claims": "1. A wireless communications apparatus comprising: an active antenna array having a plurality of subarrays; analog phase shifter networks coupled to said subarrays; digital baseband processors; and a deep channel estimation module optimizing beamforming precoding weights to maximize signal-to-interference-plus-noise ratio for mobile user equipments.",
            "cpc_class": "H04B 7/0456",
            "ipc_section": "H - Electricity",
            "filing_date": "2020-08-20",
            "assignee": "Qualcomm Inc.",
            "inventor": "Smee, J. et al.",
            "source_url": "https://patents.google.com/patent/US11082103B2/en"
        },
        {
            "patent_id": "US11343007B2",
            "title": "Quantum Key Distribution Network with Active Polarization Drift Compensation over Telecom Fiber",
            "abstract": "A secure quantum cryptographic communications system distributes entangled photon pairs across standard single-mode optical telecommunications fiber. Fast electro-optic liquid crystal retarders continuously monitor and compensate for thermal and mechanical birefringence drift, maintaining quantum bit error rates below security thresholds.",
            "claims": "1. A quantum key distribution terminal comprising: a pulsed single-photon laser source; an electro-optic polarization modulator; an optical detector measuring quantum bit error rates; and feedback control circuitry applying compensation voltages to cancel phase drift induced by fiber environment fluctuations.",
            "cpc_class": "H04L 9/0852",
            "ipc_section": "H - Electricity",
            "filing_date": "2021-04-29",
            "assignee": "Toshiba Corp.",
            "inventor": "Shields, A. et al.",
            "source_url": "https://patents.google.com/patent/US11343007B2/en"
        },
        {
            "patent_id": "US11695462B2",
            "title": "Reconfigurable Intelligent Surface (RIS) with Phase-Tunable Metamaterial Elements for Terahertz Wireless Coverage",
            "abstract": "A planar electromagnetic metamaterial metasurface dynamically reflects and focalizes terahertz signals around urban non-line-of-sight shadowing obstacles. Varactor diodes embedded within sub-wavelength unit cells modulate continuous phase delays from 0 to 360 degrees, synthesizing sharp constructive beam reflections.",
            "claims": "1. A reconfigurable intelligent surface comprising: an array of sub-wavelength metallic resonator patches; tunable varactor diode elements connected across adjacent patches; and a micro-controller applying bias control voltages to steer reflected radio waves toward designated wireless receiver blind zones.",
            "cpc_class": "H04B 7/06",
            "ipc_section": "H - Electricity",
            "filing_date": "2022-02-18",
            "assignee": "Samsung Electronics Co.",
            "inventor": "Kim, J. et al.",
            "source_url": "https://patents.google.com/patent/US11695462B2/en"
        },

        # Domain 6: Materials Science, Nanotechnology & Environmental Capture (C01B, C08L, B01D, B01J)
        {
            "patent_id": "US11028003B2",
            "title": "Graphene Oxide Nanocomposite Membrane for High-Flux Water Desalination and Heavy Metal Removal",
            "abstract": "A porous filtration membrane comprises cross-linked graphene oxide nanosheets intercalated with titanium dioxide nanoparticles. Nano-capillary channels between adjacent laminar graphene layers exhibit selective water permeation with near-complete rejection of sodium chloride ions, organic pollutants, and heavy metal contaminants.",
            "claims": "1. A water filtration composite membrane comprising: a porous polymeric support substrate; and an active separation layer disposed thereon consisting of laminated graphene oxide sheets crosslinked with diamine molecules, defining 2D interlayer sieving channels having a spacing between 0.7 nm and 1.1 nm.",
            "cpc_class": "B01D 71/021",
            "ipc_section": "C - Chemistry & Metallurgy",
            "filing_date": "2020-06-11",
            "assignee": "MIT / Lockheed Martin",
            "inventor": "Nair, R. et al.",
            "source_url": "https://patents.google.com/patent/US11028003B2/en"
        },
        {
            "patent_id": "US11420165B2",
            "title": "Metal-Organic Framework Sorbents for Direct Air Capture of Carbon Dioxide with Low-Temperature Desorption",
            "abstract": "A structured amine-functionalized metal-organic framework (MOF) sorbent selectively captures dilute carbon dioxide directly from ambient atmosphere (420 ppm). Chemi-adsorbed CO2 molecules are desorbed under mild thermal regeneration between 75°C and 90°C, lowering the energy penalty of direct air capture facilities.",
            "claims": "1. A direct air capture contactor comprising: a structured honeycomb monolith coated with a metal-organic framework having coordinatively unsaturated metal open sites functionalized with diamines; and a regeneration heating system delivering steam to release pure carbon dioxide gas at temperatures below 100°C.",
            "cpc_class": "B01J 20/226",
            "ipc_section": "C - Chemistry & Metallurgy",
            "filing_date": "2021-12-03",
            "assignee": "Climeworks AG",
            "inventor": "Wurzbacher, J. et al.",
            "source_url": "https://patents.google.com/patent/US11420165B2/en"
        },

        # Domain 7: Mechanical Engineering, Turbomachinery & Power Transmission (F01D, F03D, F04D)
        {
            "patent_id": "US10920743B2",
            "title": "Offshore Wind Turbine Blade with Active Aerodynamic Microtabs and Trailing Edge Flaps",
            "abstract": "A giant offshore wind turbine rotor blade incorporates electro-mechanically actuated microtabs and morphing trailing-edge elastomeric flaps along its outer aerodynamic span. Onboard blade-root fiber-optic strain sensors provide closed-loop feedback to damp aerodynamic fatigue loads caused by ocean wind turbulence.",
            "claims": "1. A wind turbine blade comprising: an aerodynamic airfoil shell; an array of microtabs extendable perpendicular to blade suction and pressure surfaces; fiber-optic strain gauges measuring aerodynamic blade bending moments; and an actuator control unit projecting microtabs to alleviate aerodynamic load spikes.",
            "cpc_class": "F03D 1/06",
            "ipc_section": "F - Mechanical Engineering",
            "filing_date": "2020-03-10",
            "assignee": "Vestas Wind Systems A/S",
            "inventor": "Olesen, P. et al.",
            "source_url": "https://patents.google.com/patent/US10920743B2/en"
        },
        {
            "patent_id": "US11193504B2",
            "title": "Magnetic Levitation High-Speed Turbo-Compressor with Active Sensorless Position Control",
            "abstract": "A refrigerant turbo-compressor utilizes five-axis active magnetic bearings (AMB) to levitate the high-speed rotor shaft without mechanical contact or oil lubrication. Back-electromotive-force (back-EMF) high-frequency sensorless estimation algorithms detect shaft eccentricities, preventing rotor-stator touchdown during high-pressure load transients.",
            "claims": "1. A turbo-compressor comprising: a centrifugal compressor impeller; a drive shaft; active magnetic bearing electromagnets supporting said shaft; switching power amplifiers; and a sensorless digital position regulator estimating rotor displacement from coil inductance variations and adjusting levitation currents.",
            "cpc_class": "F04D 29/058",
            "ipc_section": "F - Mechanical Engineering",
            "filing_date": "2021-02-25",
            "assignee": "Siemens Energy AG",
            "inventor": "Schulz, K. et al.",
            "source_url": "https://patents.google.com/patent/US11193504B2/en"
        },

        # Domain 8: Cybersecurity, Post-Quantum Hardware & Cryptography (G06F, H04L)
        {
            "patent_id": "US11165565B2",
            "title": "Hardware Cryptographic Accelerator for Post-Quantum Lattice-Based Key Encapsulation (Kyber)",
            "abstract": "A dedicated hardware coprocessor accelerates number theoretic transform (NTT) polynomial multiplications for post-quantum lattice cryptography (CRYSTALS-Kyber). Constant-time modular arithmetic datapaths and randomized side-channel masking prevent differential power analysis and timing leakages during private key operations.",
            "claims": "1. A cryptographic hardware accelerator comprising: an array of modular arithmetic processing elements configured to execute parallel number theoretic transform algorithms; a side-channel masking unit injecting pseudo-random entropy into intermediate register stages; and logic completing lattice key encapsulation in constant clock cycles.",
            "cpc_class": "G06F 21/72",
            "ipc_section": "G - Physics & Computing",
            "filing_date": "2020-11-19",
            "assignee": "NXP Semiconductors NV",
            "inventor": "Schwabe, P. et al.",
            "source_url": "https://patents.google.com/patent/US11165565B2/en"
        },
        {
            "patent_id": "US11552973B2",
            "title": "Real-Time Cyber-Physical Anomaly Detection in Industrial SCADA Networks Using Graph Neural Networks",
            "abstract": "An intrusion detection engine models telemetry flows and operational technology commands across electric grid SCADA networks as temporal dynamic graphs. Graph attention neural networks capture spatio-temporal dependencies between substations, alerting operators to man-in-the-middle attacks and malicious PLC firmware modifications.",
            "claims": "1. A security monitoring system comprising: a network packet inspector capturing industrial protocol traffic; a graph builder converting network transactions into dynamic graph nodes and edges; and a graph neural network evaluating node embeddings to detect anomalous command sequences indicative of cyber-physical attacks.",
            "cpc_class": "H04L 63/1425",
            "ipc_section": "H - Electricity",
            "filing_date": "2021-10-07",
            "assignee": "Cisco Systems Inc.",
            "inventor": "Das, A. et al.",
            "source_url": "https://patents.google.com/patent/US11552973B2/en"
        }
    ]

    # Attach explicit synthetic provenance, dates, citations, & family identifiers to every seed record
    from datetime import date, timedelta
    seed_patents = []
    for p in base_patents:
        seed_rec = dict(p)
        f_dt = date.fromisoformat(p["filing_date"])
        seed_rec["priority_date"] = (f_dt - timedelta(days=180)).isoformat()
        seed_rec["publication_date"] = (f_dt + timedelta(days=540)).isoformat()
        seed_rec["family_id"] = f"FAM:{p['patent_id']}"
        seed_rec["base_patent_id"] = p["patent_id"]
        seed_rec["cited_patents"] = ""
        seed_rec["cited_by_patents"] = ""
        seed_rec["source_url"] = ""  # Synthetic demonstration record: no unverified external patent URL
        seed_rec["record_origin"] = "synthetic_demo_seed"
        seed_rec["is_synthetic"] = True
        seed_rec["metadata_verified"] = False
        seed_rec["data_provenance"] = "synthetic:authored_demo_seed"
        seed_patents.append(seed_rec)

    # Link synthetic intra-domain citation chains between seed patents (older -> newer)
    by_ipc = {}
    for sr in seed_patents:
        by_ipc.setdefault(sr["ipc_section"], []).append(sr)
    for sec_group in by_ipc.values():
        sec_group.sort(key=lambda r: r["filing_date"])
        for idx_s, sr in enumerate(sec_group):
            if idx_s > 0:
                older = sec_group[idx_s - 1]
                sr["cited_patents"] = older["patent_id"]
                existing_cb = [x for x in older["cited_by_patents"].split("; ") if x]
                existing_cb.append(sr["patent_id"])
                older["cited_by_patents"] = "; ".join(existing_cb)

    # Programmatically expand base patents to 350 synthetic demonstration variants
    expanded_patents = list(seed_patents)
    variations = (
        "Advanced", "Adaptive", "Next-Generation", "High-Performance", "Integrated", "Self-Optimizing",
        "Low-Latency", "Robust", "Distributed", "High-Efficiency", "Fault-Tolerant", "Ultralow-Power",
    )

    base_count = len(seed_patents)
    target_count = 350
    for i in range(base_count, target_count):
        parent = seed_patents[i % base_count]
        var_idx = (i // base_count) % len(variations)
        prefix = variations[var_idx]
        new_id = f"SYN-VAR-{i:04d}"
        new_title = f"{prefix} {parent['title']}"
        new_abstract = (
            f"Disclosed is an enhancement to prior implementations: {parent['abstract']} "
            "The system further incorporates automated diagnostic logging, reduced power consumption circuits, "
            "and modular scalability across operational conditions."
        )
        new_claims = (
            f"1. An apparatus embodying the features of {new_title}, comprising: "
            f"processing circuitry configured to execute: {parent['claims'].split(':', 1)[-1].strip()}"
        )
        v_filing = f"2023-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}"
        v_dt = date.fromisoformat(v_filing)

        expanded_patents.append({
            "patent_id": new_id,
            "title": new_title,
            "abstract": new_abstract,
            "claims": new_claims,
            "cpc_class": parent["cpc_class"],
            "ipc_section": parent["ipc_section"],
            "priority_date": parent["priority_date"],
            "filing_date": v_filing,
            "publication_date": (v_dt + timedelta(days=365)).isoformat(),
            "assignee": parent["assignee"],
            "inventor": parent["inventor"],
            "family_id": parent["family_id"],
            "base_patent_id": parent["patent_id"],
            "cited_patents": parent["patent_id"],
            "cited_by_patents": "",
            "source_url": "",
            "record_origin": "synthetic_demo_variant",
            "is_synthetic": True,
            "metadata_verified": False,
            "data_provenance": "synthetic:programmatic_demo_variant",
        })

    df = pd.DataFrame(expanded_patents)
    df.to_csv("data/patents_real_benchmark.csv", index=False)
    print(f"Saved {len(df)} synthetic demonstration records to data/patents_real_benchmark.csv")

    # --------------------------------------------------------------------------
    # 52 Synthetic Benchmark Queries across 8 Technology Domains
    # Family-disjoint split: 10 validation families (21 queries) vs 15 test families (31 queries)
    # --------------------------------------------------------------------------
    val_base_ids = {
        "US10872291B2", "US11200492B1",  # Domain 1
        "US11183719B2", "US11575089B2",  # Domain 2
        "US11048261B2",                  # Domain 3
        "US11229699B2", "US11497426B2",  # Domain 4
        "US11082103B2",                  # Domain 5
        "US11028003B2",                  # Domain 6
        "US10920743B2",                  # Domain 7
        "US11552973B2",                  # Domain 8
    }

    benchmark_query_templates = [
        # Domain 1: AI & Computing
        ("Q01_SPARSE_TRANSFORMER", "Sparse multi-head attention neural network reducing quadratic complexity with memory routing gates", "US10872291B2", "AI & Computing"),
        ("Q02_FEDERATED_EDGE_PRIVACY", "Decentralized federated machine learning on edge devices with differential privacy and gradient quantization", "US11200492B1", "AI & Computing"),
        ("Q03_VISION_TRANSFORMER", "Hierarchical vision transformer with shifted window attention for real-time bounding box object detection", "US11481630B2", "AI & Computing"),
        ("Q04_CONTRASTIVE_EMBEDDINGS", "Contrastive representation learning aligning natural language text with visual images using InfoNCE loss", "US11593674B2", "AI & Computing"),
        ("Q05_SPIKING_NEUROMORPHIC", "Neuromorphic computing core implementing spike-timing-dependent plasticity on memristive crossbar array", "US11687799B1", "AI & Computing"),
        ("Q06_LINEAR_ATTENTION_FACTOR", "Factorized attention matrix multiplication routing query tokens to memory blocks in linear time", "US10872291B2", "AI & Computing"),
        ("Q07_EDGE_GRADIENT_QUANT", "Client-side private model training aggregating quantized 4-bit gradients with Gaussian noise injection", "US11200492B1", "AI & Computing"),

        # Domain 2: Clean Energy & Battery Technology
        ("Q08_SOLID_STATE_BATTERY", "Solid-state lithium battery using ceramic sulfide electrolyte and silicon nanowire anode to stop dendrites", "US10985412B2", "Clean Energy"),
        ("Q09_ULTRASONIC_BATTERY_SOH", "Battery management system using high-frequency ultrasonic transducers to measure state of charge and degradation", "US11183719B2", "Clean Energy"),
        ("Q10_BIDIRECTIONAL_V2G", "Vehicle-to-grid bidirectional inverter providing reactive power support with fast anti-islanding disconnect", "US11394208B2", "Clean Energy"),
        ("Q11_PEROVSKITE_TANDEM_PV", "Tandem solar cell with metal-halide perovskite top layer and textured silicon bottom layer with ITO layer", "US11575089B2", "Clean Energy"),
        ("Q12_DIRECT_AMMONIA_SOFC", "Solid oxide fuel cell with nickel-yttria stabilized zirconia cermet anode operating directly on vaporized ammonia", "US11710977B2", "Clean Energy"),
        ("Q13_SULFIDE_CERAMIC_SEPARATOR", "Rechargeable lithium cell with lithium phosphorus sulfide ceramic separator and fluoroelastomer buffer layer", "US10985412B2", "Clean Energy"),
        ("Q14_ACOUSTIC_TOF_BATTERY", "Piezoelectric pulser-receiver measuring time-of-flight acoustic wave attenuation to monitor battery mechanical health", "US11183719B2", "Clean Energy"),

        # Domain 3: Autonomous Vehicles & Robotics
        ("Q15_AUTONOMOUS_VEHICLE_FUSION", "Autonomous vehicle sensor fusion integrating solid-state lidar radar and camera images into bird eye view", "US11048261B2", "Autonomous Vehicles"),
        ("Q16_SOFT_ROBOTIC_GRIPPER", "Pneumatic soft robotic gripper fingers with embedded piezoresistive tactile sensors for delicate handling", "US11273551B2", "Robotics"),
        ("Q17_DRONE_COLLISION_AVOIDANCE", "Autonomous UAV obstacle evasion using stereoscopic camera optical flow divergence and model predictive control", "US11385652B2", "Autonomous Vehicles"),
        ("Q18_AGV_DECENTRALIZED_FLEET", "Warehouse automated guided vehicle coordination negotiating conflict-free intersection trajectories peer-to-peer", "US11623350B2", "Robotics"),
        ("Q19_LIDAR_BEV_TRANSFORMER", "Deep transformer cross-attention network converting 3D LiDAR point clouds and camera feeds into BEV grid", "US11048261B2", "Autonomous Vehicles"),
        ("Q20_TACTILE_ELASTOMER_SENSOR", "Silicone pneumatic robotic finger with embedded flexible 3D-printed pressure sensor mesh for grip modulation", "US11273551B2", "Robotics"),

        # Domain 4: Medical Devices & Healthcare
        ("Q21_RAMAN_GLUCOSE_MONITOR", "Non-invasive continuous glucose monitor measuring near-infrared laser Raman spectra from skin capillaries", "US10842404B2", "Medical Devices"),
        ("Q22_LIPID_NANOPARTICLE_MRNA", "Lipid nanoparticle formulation encapsulating mRNA with ionizable lipids and PEG for cellular delivery", "US11229699B2", "Biotech"),
        ("Q23_IMPLANT_BRAIN_INTERFACE", "Biocompatible brain-computer interface implant with flexible microelectrode shanks and inductive power charging", "US11311239B2", "Medical Devices"),
        ("Q24_SMART_HYDRATION_BOTTLE", "Smart drinking bottle with capacitive fluid sensors measuring liquid volume and sending drinking reminders", "US11497426B2", "Consumer Health"),
        ("Q25_DERMIS_OPTICAL_SPECTROMETRY", "Laser diode spectrometer detecting backscattered Raman emission fingerprints of blood glucose through skin", "US10842404B2", "Medical Devices"),
        ("Q26_IONIZABLE_LIPID_TRANSFECTION", "Nanoparticle composition comprising ionizable amine lipid and encapsulated mRNA encoding polypeptide antigen", "US11229699B2", "Biotech"),
        ("Q27_NEURAL_CMOS_TELEMETRY", "Flexible polyimide substrate supporting microelectrode recording sites and integrated CMOS spike amplifier circuits", "US11311239B2", "Medical Devices"),
        ("Q28_CAPACITIVE_FLUID_VESSEL", "Insulated drinking vessel with longitudinal capacitive sensors detecting fluid level and optical pulse oximetry", "US11497426B2", "Consumer Health"),

        # Domain 5: Telecommunications & Quantum Networks
        ("Q29_MASSIVE_MIMO_BEAMFORMING", "Active antenna array base station performing hybrid analog-digital beamforming with deep learning channel estimation", "US11082103B2", "Telecommunications"),
        ("Q30_QUANTUM_KEY_DISTRIBUTION", "Quantum key distribution system compensating polarization birefringence drift across telecom optical fiber", "US11343007B2", "Telecommunications"),
        ("Q31_RECONFIGURABLE_METASURFACE", "Reconfigurable intelligent surface with varactor-tuned metamaterial unit cells steering terahertz radio signals", "US11695462B2", "Telecommunications"),
        ("Q32_MILLIMETER_WAVE_CSI", "Convolutional neural network estimating millimeter-wave channel state information from compressed pilot signals", "US11082103B2", "Telecommunications"),
        ("Q33_ENTANGLED_PHOTON_CRYPTO", "Pulsed single-photon laser terminal with electro-optic phase modulators maintaining low quantum bit error rate", "US11343007B2", "Telecommunications"),

        # Domain 6: Materials Science & Carbon Capture
        ("Q34_GRAPHENE_DESALINATION", "Cross-linked graphene oxide nanocomposite membrane with laminar nano-capillary channels for water desalination", "US11028003B2", "Materials Science"),
        ("Q35_MOF_CARBON_CAPTURE", "Amine-functionalized metal-organic framework honeycomb monolith for direct ambient air carbon dioxide capture", "US11420165B2", "Environmental"),
        ("Q36_LAMINAR_SIEVING_MEMBRANE", "Polymeric substrate coated with laminated graphene oxide sheets crosslinked by diamines for 1 nm sieving channels", "US11028003B2", "Materials Science"),
        ("Q37_DIRECT_AIR_CO2_DESORPTION", "Structured MOF contactor releasing pure carbon dioxide gas under low-temperature steam desorption below 100 C", "US11420165B2", "Environmental"),

        # Domain 7: Mechanical Systems & Turbomachinery
        ("Q38_WIND_TURBINE_MICROTAB", "Offshore wind turbine rotor blade with electro-mechanical microtabs and trailing edge flaps to alleviate load spikes", "US10920743B2", "Mechanical"),
        ("Q39_MAGNETIC_LEV_COMPRESSOR", "Centrifugal refrigerant turbo-compressor supported by five-axis active magnetic bearings with sensorless position control", "US11193504B2", "Mechanical"),
        ("Q40_BLADE_FIBER_STRAIN_DAMPING", "Fiber-optic strain gauge closed-loop control modulating aerodynamic microtabs against ocean wind turbulence", "US10920743B2", "Mechanical"),
        ("Q41_AMB_SENSORLESS_TOUCHDOWN", "High-frequency back-EMF estimation algorithm detecting rotor shaft eccentricity without physical displacement probes", "US11193504B2", "Mechanical"),

        # Domain 8: Hardware Cybersecurity & Cryptography
        ("Q42_POST_QUANTUM_LATTICE", "Hardware cryptographic accelerator executing number theoretic transform modular arithmetic for Kyber lattice key exchange", "US11165565B2", "Cybersecurity"),
        ("Q43_SCADA_GRAPH_ANOMALY", "Industrial SCADA network intrusion detection converting telemetry into dynamic graphs analyzed by graph neural networks", "US11552973B2", "Cybersecurity"),
        ("Q44_CONSTANT_TIME_NTT_COPROCESSOR", "Cryptographic modular arithmetic processing core with randomized side-channel masking resisting power analysis", "US11165565B2", "Cybersecurity"),
        ("Q45_PLC_ANOMALY_DETECTION", "Graph attention network evaluating industrial command packet flows between substations to detect MITM attacks", "US11552973B2", "Cybersecurity"),

        # Additional Cross-Cutting & Advanced Queries
        ("Q46_BATTERY_DENDRITE_SUPPRESSION", "Electrolyte interface layer suppressing lithium metal dendrite growth in high-rate rechargeable cells", "US10985412B2", "Clean Energy"),
        ("Q47_TACTILE_PRODUCE_GRASPING", "Elastomeric soft gripper fingers modulating fluid pressure to prevent bruising during delicate fruit handling", "US11273551B2", "Robotics"),
        ("Q48_OPTICAL_GLUCOSE_REGRESSION", "Machine learning regression separating glucose absorption signatures from skin albumin and water interference", "US10842404B2", "Medical Devices"),
        ("Q49_METASURFACE_TERAHERTZ_STEERING", "Varactor diode phase modulation focusing high-frequency carrier waves around building obstructions", "US11695462B2", "Telecommunications"),
        ("Q50_MOF_DESORPTION_REGENERATION", "Low thermal energy regeneration of chemi-adsorbed CO2 molecules using atmospheric monolith contactors", "US11420165B2", "Environmental"),
        ("Q51_LATTICE_SIDE_CHANNEL_MASKING", "Pseudo-random noise injection into polynomial multiplication registers preventing cryptographic key leakage", "US11165565B2", "Cybersecurity"),
        ("Q52_DECENTRALIZED_AGV_RESERVATION", "Space-time reservation routing on mobile robot fleets eliminating deadlock without central dispatch servers", "US11623350B2", "Robotics"),
    ]

    benchmark_queries = []
    qrels_lines = []

    for qid, qtext, primary_doc_id, domain in benchmark_query_templates:
        primary_doc = next(p for p in expanded_patents if p["patent_id"] == primary_doc_id)
        fam_id = primary_doc["family_id"]
        sibling_ids = [p["patent_id"] for p in expanded_patents if p["family_id"] == fam_id]
        relevant_ids = [primary_doc_id] + [sid for sid in sibling_ids if sid != primary_doc_id][:6]
        split = "val" if primary_doc_id in val_base_ids else "test"

        # Assign deterministic graded relevance (0-3) and query cutoff_date for temporal evaluation
        graded_rel = {primary_doc_id: 3}
        for s_idx, sid in enumerate(relevant_ids[1:]):
            graded_rel[sid] = 2 if s_idx < 3 else 1

        # Cutoff date separates pre-cutoff prior art from post-cutoff 2024 programmatic publications
        cutoff_date = "2023-12-31"

        benchmark_queries.append({
            "query_id": qid,
            "query": qtext,
            "domain": domain,
            "cpc_class": primary_doc["cpc_class"],
            "ipc_section": primary_doc["ipc_section"],
            "family_id": fam_id,
            "split": split,
            "cutoff_date": cutoff_date,
            "relevant_ids": relevant_ids,
            "graded_relevance": graded_rel,
            "relevance_label_origin": "synthetic_programmatic_family_match_graded_0_to_3",
            "is_synthetic": True,
        })

        for rid in relevant_ids:
            qrels_lines.append(f"{qid} 0 {rid} {graded_rel[rid]}")

    with open("data/benchmark_queries.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_queries, f, indent=2)
    print(f"Saved {len(benchmark_queries)} synthetic benchmark queries to data/benchmark_queries.json")

    with open("data/qrels.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(qrels_lines) + "\n")
    print(f"Saved {len(qrels_lines)} programmatic synthetic qrels to data/qrels.txt")

    # Generate training triplets STRICTLY from validation-split queries/families to prevent test leakage
    val_family_set = {q["family_id"] for q in benchmark_queries if q["split"] == "val"}
    test_family_set = {q["family_id"] for q in benchmark_queries if q["split"] == "test"}

    training_triplets = []
    for q in benchmark_queries:
        if q["split"] != "val":
            continue
        pos_id = q["relevant_ids"][0]
        pos_doc = next(p for p in expanded_patents if p["patent_id"] == pos_id)
        # Hard negatives only from non-test families in a different IPC section
        neg_candidates = [
            p for p in expanded_patents
            if p["ipc_section"] != pos_doc["ipc_section"] and p["family_id"] not in test_family_set
        ]
        for neg_doc in rng.sample(neg_candidates, min(3, len(neg_candidates))):
            training_triplets.append({
                "query_id": q["query_id"],
                "family_id": q["family_id"],
                "split": "train_from_val",
                "domain": q["domain"],
                "cpc_class": q["cpc_class"],
                "ipc_section": q["ipc_section"],
                "anchor": q["query"],
                "positive": f"{pos_doc['title']}. {pos_doc['abstract']}",
                "negative": f"{neg_doc['title']}. {neg_doc['abstract']}",
                "is_synthetic": True,
            })

    with open("data/patent_training_pairs.json", "w", encoding="utf-8") as f:
        json.dump(training_triplets, f, indent=2)
    print(f"Saved {len(training_triplets)} leak-free synthetic training triplets to data/patent_training_pairs.json")

    provenance_manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_synthetic": True,
        "metadata_verified": False,
        "warning": (
            "SYNTHETIC DEMONSTRATION BENCHMARK: Records, queries, and qrels are authored/programmatic "
            "demonstration artifacts and MUST NOT be reported as verified real-world USPTO retrieval evidence."
        ),
        "corpus_summary": {
            "total_records": len(expanded_patents),
            "seed_records": base_count,
            "programmatic_variants": len(expanded_patents) - base_count,
            "unique_families": len({p["family_id"] for p in expanded_patents}),
        },
        "query_summary": {
            "total_queries": len(benchmark_queries),
            "val_queries": sum(1 for q in benchmark_queries if q["split"] == "val"),
            "test_queries": sum(1 for q in benchmark_queries if q["split"] == "test"),
            "val_families": sorted(val_family_set),
            "test_families": sorted(test_family_set),
            "val_test_family_overlap": len(val_family_set.intersection(test_family_set)),
            "relevance_label_origin": "synthetic_programmatic_family_match_graded_0_to_3",
            "graded_relevance_scale": {
                "0": "Not Relevant",
                "1": "Marginally Related Family Variant",
                "2": "Relevant Prior Art Variant",
                "3": "Primary Anchor Patent / Highly Relevant",
            },
            "temporal_cutoff_policy": "Each query includes cutoff_date='2023-12-31' separating pre-2024 prior art from 2024 programmatic variants.",
        },
        "training_pairs_summary": {
            "total_triplets": len(training_triplets),
            "source_splits": sorted({t["split"] for t in training_triplets}),
            "test_family_leakage_count": sum(1 for t in training_triplets if t["family_id"] in test_family_set),
        },
    }
    with open("data/benchmark_provenance.json", "w", encoding="utf-8") as f:
        json.dump(provenance_manifest, f, indent=2)
    print("Saved benchmark provenance manifest to data/benchmark_provenance.json")


if __name__ == "__main__":
    generate_data()
