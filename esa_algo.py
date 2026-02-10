import math
import numpy as np
import matplotlib.pyplot as plt


# Given Documents
d1 = "scary green crocodile"
d2 = "scary green big"
d3 = "small crocodile"
docs = [d1, d2, d3]
concepts = ["d1", "d2", "d3"] # This documents act as opur Wikipedia concepts
N = len(docs)


# Splitting to extract unique vocab from documents.
vocab = sorted(set(" ".join(docs).lower().split()))
print(f"Vocabs are: {vocab}\n")


# TF Matrix
# Now we calculate the raw count of each term in a document
# creating a null matrix to store the values. Here 5 x 3 matrix will be created.
tf_matrix = np.zeros((len(vocab), N))
print(f"TF Matrix is: {tf_matrix}\n")

#Counting individual vocab in documents and representing in matrix.
for i, term in enumerate(vocab):
    for j, doc in enumerate(docs):
        tf_matrix[i, j] = doc.lower().split().count(term)

# now tf_matrix represent the matrix containing the frequency of vocab in each documents.
print(f"TF Matrix is: {tf_matrix}\n")


# IDF Weights calculation. 
idf_weights = {}
for term in vocab:
    #counting total number of documents containing the term.
    ft = sum(1 for doc in docs if term in doc.lower().split())
    #calculating idf weight
    idf_weights[term] = math.log2(N / ft)

print(f"IDF Weights are: {idf_weights}\n")

# TF-IDF Matrix
tfidf_matrix = np.zeros((len(vocab), N))
# This dictionary acts as our inverted index.
weighted_inverted_index = {}
for i, term in enumerate(vocab):
    weights = []
    for j, doc in enumerate(docs):
        #counting frequency of each tern in documents
        tf = doc.lower().split().count(term)
        #multiplying tf with idf weight
        tfidf = tf * idf_weights[term]
        #Tf-IDF values are stored in a matrix
        tfidf_matrix[i, j] = tfidf
        weights.append(tfidf)
    weighted_inverted_index[term] = np.array(weights)

print(f"TF-IDF Matrix is: {tfidf_matrix}\n")

print("Semantic Association for individual vocab:\n")
for t, wei in weighted_inverted_index.items():
    print(f"{t}: {[f'{w:.3f}' for w in wei]}")

# Function to give a final vector interpretation
# like it give the semantic representation for "big crocodile", "scary crocodile", "green crocodile" etc
def semantic_interpreter(text):
    words = text.lower().split()
    #initializing interpretation vector
    vector = np.zeros(N)

    for word in words:
        if word in weighted_inverted_index:
            vector += weighted_inverted_index[word]
    return vector


# Task 1 
print("#" * 50)
task1_text = "green crocodile"
print(f"\nTask 1 vector: '{task1_text}'")

words = task1_text.lower().split()
for word in words:
    if word in weighted_inverted_index:
        print(f"{word}: {np.array(weighted_inverted_index[word])}")

# calculate the final association vector for "green crocodile"
v_green_crocodile = semantic_interpreter(task1_text)
print(f"Final: {v_green_crocodile}")
# Using argmax to extract index of maximum value
print(f"Most relevant: d{np.argmax(v_green_crocodile)+1}")
print("#" * 50)




print("#" * 50)
# Task 2
print("\n--- Task 2: Similarity ---")
text1 = "big crocodile"
text2 = "scary crocodile"
V1 = semantic_interpreter(text1)
V2 = semantic_interpreter(text2)
similarity = np.dot(V1, V2) / (np.linalg.norm(V1) * np.linalg.norm(V2))
print(f"'{text1}': {V1}")
print(f"'{text2}': {V2}")
print(f"Similarity: {similarity:.4f}")
print("#" * 50)



#Plots
# All Plots in one figure with 4 subplots
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 7))


# Plot 1: TF-IDF Matrix
ax1.imshow(tfidf_matrix, cmap='Oranges', aspect='auto') 
ax1.set_xticks([0, 1, 2])
ax1.set_xticklabels(['d1', 'd2', 'd3'], fontsize=9) 
ax1.set_yticks(range(len(vocab))) 
ax1.set_yticklabels(vocab, fontsize=8) 
for i in range(len(vocab)):
    for j in range(N):
        ax1.text(j, i, f'{tfidf_matrix[i,j]:.2f}', ha='center', va='center', fontsize=8)
ax1.set_title('TF-IDF Matrix', fontsize=11, fontweight='bold')
ax1.set_xlabel('TF-IDF weights for each term', fontsize=9, style='italic')


# Plot 2: Task 1
ax2.bar([0, 1, 2], v_green_crocodile, color='forestgreen') 
ax2.set_xticks([0, 1, 2]) 
ax2.set_xticklabels(['d1', 'd2', 'd3'], fontsize=9)
ax2.set_ylabel('TF-IDF Score', fontsize=9)
ax2.set_title("Task 1: 'green crocodile'", fontsize=11, fontweight='bold')
ax2.set_xlabel('Document relevance scores', fontsize=9, style='italic')
ax2.tick_params(axis='y', labelsize=8)
ax2.grid(axis='y', alpha=0.3)


# Plot 3: Vector Comparison
width = 0.3
x_pos = np.arange(N)
ax3.bar(x_pos - width/2, V1, width, label=text1, color='forestgreen')
ax3.bar(x_pos + width/2, V2, width, label=text2, color='darkorange')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(['d1', 'd2', 'd3'], fontsize=9) 
ax3.set_ylabel('TF-IDF Score', fontsize=9)
ax3.set_title('Vector Comparison', fontsize=11, fontweight='bold')
ax3.set_xlabel(f"'{text1}' vs '{text2}'", fontsize=9, style='italic')
ax3.legend(fontsize=8)
ax3.tick_params(axis='y', labelsize=8)
ax3.grid(axis='y', alpha=0.3) 


# Plot 4: Similarity Score
ax4.barh([0], [similarity], color='teal', height=0.4)
ax4.set_xlim(0, 1)
ax4.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax4.set_yticks([])
ax4.set_xlabel('Similarity Score', fontsize=9)
ax4.set_title(f'Cosine Similarity: {similarity:.4f}', fontsize=12, fontweight='bold')
ax4.text(0.5, -0.2, f"Between '{text1}' and '{text2}'", ha='center', fontsize=9, style='italic', transform=ax4.transAxes)
ax4.tick_params(axis='x', labelsize=8)
ax4.grid(axis='x', alpha=0.3)


plt.tight_layout()
plt.savefig('all_plots.png', dpi=150, bbox_inches='tight')
print("\nSaved: all_plots.png")
plt.show()





