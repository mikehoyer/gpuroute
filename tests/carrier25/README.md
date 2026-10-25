Fixture from the REAL (not synthetic) adsb-receiver carrier (25 Oct 2026, 05:26 regeneration; board sha256 66db577a...):
problem.json = route_pcb.py's stage-2 export (physics sidecar applied), routes_smooth.npz = gpuroute's checkpoint
after negotiation / clean-up / smoothing at route_pcb's settings + via_pad_gap 0.25, hist_inc 3.0 (branch repath,
HIP; the negotiation already keeps vias off the pads, so the test exercises the polish, repath, clean-up and bus
passes). master's final route of the same problem (hist 3.0): 1029 segments, 19 staircases (258 segments), 174 tiny
jogs, 144 right angles, 115 router vias under 0.25 mm from an SMD pad. The owner's
25 Oct review of this board ("This trace could have been done to eliminate the weird staircase trace on the bottom",
/+3V3_GPS at U6 / C24; vias touching their pads; wiggles in the CM4 bundle) is tests/test_owner_case.py.
