import random

# --- 1. DEFINE THE PROBLEM (Supply Chain Job Scheduling) ---
# Each job has: (Job_ID, Processing_Time, Due_Date, Priority_Weight)
JOBS = [
    {"id": "J1", "time": 4, "due": 10, "weight": 3},
    {"id": "J2", "time": 7, "due": 12, "weight": 5},
    {"id": "J3", "time": 2, "due": 6,  "weight": 2},
    {"id": "J4", "time": 6, "due": 18, "weight": 4},
    {"id": "J5", "time": 3, "due": 9,  "weight": 1},
    {"id": "J6", "time": 5, "due": 15, "weight": 5},
]

# --- 8. GENE EXPRESSION (Genotype -> Phenotype) ---
def express_genes(chromosome):
    """
    Translates a raw numeric chromosome [w1, w2, w3] into a functional
    dispatching heuristic that sequences all jobs.
    """
    w_time, w_due, w_weight = chromosome

    # Calculate a priority score for each job using the expressed rule:
    # Lower score = scheduled earlier
    def priority_rule(job):
        return (w_time * job["time"]) + (w_due * job["due"]) - (w_weight * job["weight"])

    # Express the functional schedule by sorting jobs via the evolved rule
    schedule = sorted(JOBS, key=priority_rule)
    return schedule

# --- 4. EVALUATE FITNESS ---
def evaluate_fitness(schedule):
    """
    Evaluates the expressed schedule by calculating Total Weighted Tardiness.
    Since we want to MINIMIZE tardiness, fitness is inverted (higher is better).
    """
    current_time = 0
    total_weighted_tardiness = 0

    for job in schedule:
        current_time += job["time"]
        tardiness = max(0, current_time - job["due"])
        total_weighted_tardiness += tardiness * job["weight"]

    # Return inverse fitness (1 / (1 + penalty)) so 1.0 is a perfect schedule
    return 1.0 / (1.0 + total_weighted_tardiness), total_weighted_tardiness

# --- GENETIC OPERATORS (Init, Selection, Crossover, Mutation) ---
def create_chromosome(num_genes=3):
    # Random weights between -5.0 and 5.0
    return [random.uniform(-5.0, 5.0) for _ in range(num_genes)]

def tournament_selection(population, fitnesses, k=3):
    selected = random.sample(list(zip(population, fitnesses)), k)
    return max(selected, key=lambda item: item[1])[0]

def crossover(parent1, parent2):
    point = random.randint(1, len(parent1) - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2

def mutate(chromosome, mutation_rate=0.2):
    return [
        gene + random.gauss(0, 0.5) if random.random() < mutation_rate else gene
        for gene in chromosome
    ]

# --- MAIN GEA LOOP ---
def run_gea(pop_size=40, generations=100, crossover_rate=0.8, mutation_rate=0.2):
    # Step 3: Initialize Population
    population = [create_chromosome() for _ in range(pop_size)]
    best_schedule = None
    best_fitness = -1.0
    best_penalty = float("inf")
    best_genes = None

    # Step 9: Iterate over generations
    for gen in range(generations):
        fitnesses = []

        for seq in population:
            # Step 8: Gene Expression
            schedule = express_genes(seq)
            # Step 4: Evaluate Fitness
            fitness, penalty = evaluate_fitness(schedule)
            fitnesses.append(fitness)

            # Step 10 (Track Best)
            if fitness > best_fitness:
                best_fitness = fitness
                best_penalty = penalty
                best_schedule = schedule
                best_genes = seq

        new_population = []
        while len(new_population) < pop_size:
            # Step 5: Selection
            p1 = tournament_selection(population, fitnesses)
            p2 = tournament_selection(population, fitnesses)

            # Step 6: Crossover
            if random.random() < crossover_rate:
                c1, c2 = crossover(p1, p2)
            else:
                c1, c2 = p1[:], p2[:]

            # Step 7: Mutation
            new_population.append(mutate(c1, mutation_rate))
            if len(new_population) < pop_size:
                new_population.append(mutate(c2, mutation_rate))

        population = new_population

    return best_genes, best_schedule, best_penalty

# --- RUN & OUTPUT ---
if __name__ == "__main__":
    random.seed(42)
    genes, schedule, penalty = run_gea()

    print(f"Evolved Rule Weights (Time, Due, Priority): {[round(g, 2) for g in genes]}")
    print(f"Minimum Weighted Tardiness Penalty: {penalty}")
    print("Optimal Job Dispatch Order:", " -> ".join(job["id"] for job in schedule))
