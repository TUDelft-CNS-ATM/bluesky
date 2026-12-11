# Reconstructed incidents

Eight accidents and incidents, each reconstructed from its published
investigation report as a static traffic picture.

Each file creates the aircraft involved at the positions, altitudes, headings
and speeds they had just before the event, then holds. There are no scripted
trajectories: the files show the geometry of the conflict, not how it
developed. Positions are the author's reading of the reports, not recorded
radar or ADS-B data, so treat them as approximate.

| File | Event | Source |
| --- | --- | --- |
| `incident-tenerife-1977.scn` | KLM 4805 and Pan Am 1736, runway collision in fog, Los Rodeos (GCXO), 27 March 1977 | Spanish CIAIAC final report, as published by ICAO |
| `incident-avianca052-1990.scn` | Avianca 052, fuel exhaustion after holding for New York Kennedy (KJFK), 25 January 1990 | NTSB/AAR-91/04 |
| `incident-lax-1991.scn` | USAir 1493 and SkyWest 5569, runway collision, Los Angeles (KLAX), 1 February 1991 | NTSB/AAR-91/08 |
| `incident-linate-2001.scn` | SAS 686 and Cessna Citation D-IEVX, runway collision in fog, Milan Linate (LIML), 8 October 2001 | ANSV final report |
| `incident-comair5191-2006.scn` | Comair 5191, takeoff from the wrong runway, Lexington (KLEX), 27 August 2006 | NTSB/AAR-07/05 |
| `incident-dca-2025.scn` | PSA 5342 and a US Army H-60, midair collision on approach to Washington National (KDCA), 29 January 2025 | NTSB/AIR-26/02, docket DCA25MA108 |
| `incident-lga-2025.scn` | American Eagle 4736 and United 2657, rejected takeoff with an aircraft on the runway, New York LaGuardia (KLGA), May 2025 | FAA and NTSB investigations opened May 2025; no final report published |
| `incident-jfk-2026.scn` | American Eagle 4464 and Air Canada Express 554, loss of separation on parallel approaches, New York Kennedy (KJFK), April 2026 | FAA investigation opened April 2026; no final report published |

The last two have no final report yet. Their geometry comes from the
figures reported at the time and will need revisiting when the reports
appear.

## Running one

    python BlueSky.py --scenfile incidents/incident-linate-2001.scn

## Where they come from

The files are exported from the scenario corpus of an open-source air traffic
control alerting prototype, where each reconstruction is used as a test case:
<https://github.com/fbritoferreira/atc-decision-support>. Corrections are
welcome, either here or there.
