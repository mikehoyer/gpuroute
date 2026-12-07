Fixture from a 4-layer Compute Module carrier board (unrouted stage-2 export):
problem.json = route_pcb.py's stage-2 export (physics sidecar applied), routes_smooth.npz = gpuroute's checkpoint
after negotiation / clean-up / smoothing at route_pcb's settings + via_pad_gap 0.25, hist_inc 3.0 (branch repath,
HIP; the negotiation already keeps vias off the pads, so the test exercises the polish, repath, clean-up and bus
passes). master's final route of the same problem (hist 3.0): 1029 segments, 19 staircases (258 segments), 174 tiny
jogs, 144 right angles, 115 router vias under 0.25 mm from an SMD pad. The regression test covering
staircases on B.Cu (`/+3V3_GPS` at U6 / C24), via-to-pad wicking clearance, and bus wiggles in the CM4
bundle is `tests/test_carrier_regression.py`.
