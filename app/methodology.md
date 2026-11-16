### How the estimates are made

Google Maps, Apple Maps and Waze don't publish their routing data, so this tool **re-creates
their decision**. Every navigation app recommends the *fastest* route given current travel
times. When an arterial jams at rush hour, a residential street can become the fastest
option, and the apps send drivers down it.

1. **Road network.** OpenStreetMap supplies every drivable road in Leon County: road class,
   speed limits, lanes and one-way rules. Each road segment gets an hourly capacity.
2. **Who drives where.** U.S. Census **LODES 2023** lists home → work locations for about
   121,000 commuters at the census-block level, including people commuting in from
   Gadsden, Wakulla, Jefferson and Liberty counties.
3. **Calibration.** Commuter demand is scaled so that simulated peak-hour volumes on
   FDOT-counted roads match the observed peak hour (AADT × K-factor).
4. **Free-flow routing.** Every trip takes the fastest path at posted speeds, as if there
   were no traffic.
5. **Rush-hour routing (the "app" scenario).** Roads slow down as they fill, using the
   standard Bureau of Public Roads volume-delay function. Everyone is re-routed on the new
   times, and this repeats (method of successive averages) until routes settle. This is
   the *user equilibrium* that congestion-aware navigation pushes traffic toward.
6. **Through traffic.** A *neighborhood* is a cluster of local streets bounded by major
   roads. A trip counts as through traffic on a street when **both its origin and its
   destination are outside that street's neighborhood**.
7. **Daily through traffic & risk.** The simulation gives each street's through-traffic
   **share** over the day: the two rush hours use congestion-aware routing and the rest of the
   day (expanded with the FDOT K-factor) uses free-flow routing. Daily through vehicles = that
   share × ML-predicted daily traffic (step 8). On streets outside the ML model's range, the
   simulated through volume is used directly. **Risk level:** Low < 100 · Moderate 100–499 ·
   High 500–1,499 · Severe ≥ 1,500 through vehicles per day (both directions). Only streets
   whose neighborhood has at least 25 resident commuters are ranked, which excludes mall ring
   roads and connector stubs.
8. **Machine learning (total daily traffic).** A gradient-boosted model is trained on
   **FDOT 2025 counts** (394 counted road sections) to predict total **AADT** with an 80%
   interval from simulated flows and road attributes. It is validated with **spatial
   cross-validation**, holding out whole areas of the county. The counts cover mostly
   collectors and arterials, so the model is flagged **low confidence** on streets quieter
   than anything it was trained on.
9. **Routing check.** On 40 sampled commuter trips, our fastest paths matched the open-source
   **OSRM** router's route (median overlap 100%; 85% of trips overlap by more than 90%).

### Limitations, honestly

* These are **model estimates, not measured app data**. Use them to spot candidate
  problem streets, then confirm with a real traffic count (ask the city's
  traffic engineering staff).
* Demand covers commuting patterns only; other trips are assumed to follow similar
  origin–destination patterns. School and event traffic is not modeled.
* OpenStreetMap sometimes tags rural connector roads as "residential", which can inflate
  their through-traffic scores.
* The what-if tool holds travel times on other roads fixed. It shows where displaced
  drivers go first, not the full new equilibrium.
* Counts used for training are mostly collectors and arterials, so AADT error is higher
  on low-volume streets (see table below).
* Turn and stop-sign delays aren't modeled. Free-flow times run ~24% faster than OSRM's,
  which can make zig-zag shortcuts look slightly more attractive than they really are.
