from graphviz import Digraph

def create_carp_rag_diagram(output_path="results/figures/carp_rag_architecture"):
    dot = Digraph(format="png")
    dot.attr(rankdir="LR", size="11,5")

    # Node style
    dot.attr('node', shape='box', style='rounded,filled', color='lightblue2')

    # Nodes
    dot.node('Q', 'User Query')

    dot.node('C', 'Complexity\nEstimator')
    dot.node('P', 'Adaptive Planner\n(k selection)')

    dot.node('R', 'Vector Store\n(FAISS Retrieval)')
    dot.node('CTX', 'Top-k Context\nAssembly')

    dot.node('G', 'LLM Generator\n(QA Model)')
    dot.node('A', 'Generated Answer')

    dot.node('E', 'Evaluation\n(EM, F1, Latency)')

    # Edges (forward pipeline)
    dot.edge('Q', 'C')
    dot.edge('C', 'P')
    dot.edge('P', 'R', label='k')
    dot.edge('R', 'CTX')
    dot.edge('CTX', 'G')
    dot.edge('G', 'A')
    dot.edge('A', 'E')

    # 🔥 Feedback loop (dashed = optional learning)
    dot.edge('E', 'P', label='feedback', style='dashed', color='gray')

    # Save
    dot.render(output_path, cleanup=True)
    print(f"Figure saved to: {output_path}.png")


if __name__ == "__main__":
    create_carp_rag_diagram()