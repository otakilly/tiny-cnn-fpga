# DE10-Lite 50 MHz clock constraint
create_clock -name clk50 -period 20.000 [get_ports MAX10_CLK1_50]

derive_clock_uncertainty

# buttons and switches are synced internally
set_false_path -from [get_ports {KEY[*] SW[*]}]

# LEDs and 7-segment displays
set_false_path -to [get_ports {LEDR[*] HEX0[*] HEX1[*] HEX2[*] HEX3[*] HEX4[*] HEX5[*]}]
