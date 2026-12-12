module priority_encoder_64to6 (
    input  wire [63:0] req,
    output reg  [5:0]  grant_id,
    output reg         valid
);
    integer i;
    always @(*) begin
        grant_id = 6'd0;
        valid = 1'b0;
        for (i = 63; i >= 0; i = i - 1) begin
            if (req[i]) begin
                grant_id = i[5:0];
                valid = 1'b1;
            end
        end
    end
endmodule
