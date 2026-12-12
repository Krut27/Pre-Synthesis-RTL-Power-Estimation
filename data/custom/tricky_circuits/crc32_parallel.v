module crc32_parallel (
    input  wire [7:0]  data_in,
    input  wire [31:0] crc_in,
    output wire [31:0] crc_out
);
    wire [7:0] d = data_in;
    wire [31:0] c = crc_in;
    // Standard IEEE 802.3 32-bit polynomial XOR trees
    assign crc_out[0]  = d[7] ^ d[6] ^ d[0] ^ c[24] ^ c[30] ^ c[31];
    assign crc_out[1]  = d[6] ^ d[1] ^ d[0] ^ c[25] ^ c[31] ^ c[24];
    assign crc_out[2]  = d[2] ^ d[1] ^ d[0] ^ c[26] ^ c[24] ^ c[25];
    assign crc_out[3]  = d[3] ^ d[2] ^ d[1] ^ c[27] ^ c[25] ^ c[26];
    assign crc_out[4]  = d[7] ^ d[6] ^ d[4] ^ d[3] ^ d[2] ^ d[0] ^ c[24] ^ c[28] ^ c[26] ^ c[27] ^ c[30] ^ c[31];
    assign crc_out[5]  = d[5] ^ d[4] ^ d[3] ^ d[1] ^ c[29] ^ c[27] ^ c[28] ^ c[25];
    assign crc_out[6]  = d[6] ^ d[5] ^ d[4] ^ d[2] ^ c[30] ^ c[28] ^ c[29] ^ c[26];
    assign crc_out[7]  = d[7] ^ d[6] ^ d[5] ^ d[3] ^ c[31] ^ c[29] ^ c[30] ^ c[27];
    assign crc_out[8]  = d[7] ^ d[6] ^ d[4] ^ d[0] ^ c[24] ^ c[28] ^ c[30] ^ c[31];
    assign crc_out[9]  = d[5] ^ d[1] ^ c[25] ^ c[29];
    assign crc_out[10] = d[6] ^ d[2] ^ c[26] ^ c[30];
    assign crc_out[11] = d[7] ^ d[3] ^ c[27] ^ c[31];
    assign crc_out[12] = d[4] ^ d[0] ^ c[24] ^ c[28];
    assign crc_out[13] = d[5] ^ d[1] ^ c[25] ^ c[29];
    assign crc_out[14] = d[6] ^ d[2] ^ c[26] ^ c[30];
    assign crc_out[15] = d[7] ^ d[3] ^ c[27] ^ c[31];
    assign crc_out[16] = d[4] ^ c[28];
    assign crc_out[17] = d[5] ^ c[29];
    assign crc_out[18] = d[6] ^ c[30];
    assign crc_out[19] = d[7] ^ c[31];
    assign crc_out[20] = c[0];
    assign crc_out[21] = c[1];
    assign crc_out[22] = d[7] ^ d[6] ^ d[0] ^ c[2] ^ c[24] ^ c[30] ^ c[31];
    assign crc_out[23] = d[7] ^ d[1] ^ d[0] ^ c[3] ^ c[25] ^ c[31];
    assign crc_out[24] = d[2] ^ d[1] ^ c[4] ^ c[26];
    assign crc_out[25] = d[3] ^ d[2] ^ c[5] ^ c[27];
    assign crc_out[26] = d[7] ^ d[6] ^ d[4] ^ d[3] ^ d[0] ^ c[6] ^ c[24] ^ c[28] ^ c[30] ^ c[31];
    assign crc_out[27] = d[5] ^ d[4] ^ d[1] ^ c[7] ^ c[25] ^ c[29];
    assign crc_out[28] = d[6] ^ d[5] ^ d[2] ^ c[8] ^ c[26] ^ c[30];
    assign crc_out[29] = d[7] ^ d[6] ^ d[3] ^ c[9] ^ c[27] ^ c[31];
    assign crc_out[30] = d[7] ^ d[4] ^ c[10] ^ c[28];
    assign crc_out[31] = d[5] ^ c[11] ^ c[29];
endmodule
