# ModiDeC2_TranscriptomeWise_RNAmod_detection

ModiDeC2 is the new version of our software, which has a new architecture that allows the AI model
to detect RNA modifications in a transcriptome-wise manner. ModiDeC2 can be, in theory, retrained
for any type of RNA modification because our pipeline uses olgios having modified and unmodified nucleotides
surrounded by degenerate (or random) N bases. This allows the neural network to learn RNA modification
in a large scale of different condition and k-mer combinations.
