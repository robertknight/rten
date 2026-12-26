// The matrices for each step are from "Fast Algorithms for Convolutional Neural Networks"
// (Lavin and Gray, 2015).

// Number of elements in each dimension of a transformed tile.
const SIZE: u32 = 6;

// Number of elements that each tile produces in each dimension of the output.
const OUT_SIZE: u32 = 4;
