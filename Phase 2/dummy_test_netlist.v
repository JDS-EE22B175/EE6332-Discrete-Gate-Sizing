
module top (a, b, clk, out);
  input a, b, clk;
  output out;
  wire n1, n2, n3;
  inv g1 (.O(n1), .I(a));
  nand g2 (.O(n2), .A(n1), .B(b));
  nor g3 (.O(n3), .A(n2), .B(clk));
  buf g4 (.O(out), .I(n3));
endmodule
        