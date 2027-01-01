# Which ways does `osmium extract` keep when they cross the side of an area? Node 1 is inside, the nodes 2 and 3 are outside.
set -e
cat > crossing.osm <<'XML'
<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
<node id="1" version="1" lat="1" lon="1"/><node id="2" version="1" lat="1" lon="5"/><node id="3" version="1" lat="1" lon="6"/>
<way id="11" version="1"><nd ref="1"/><nd ref="2"/><tag k="highway" v="first_node_inside"/></way>
<way id="12" version="1"><nd ref="2"/><nd ref="1"/><tag k="highway" v="last_node_inside"/></way>
<way id="13" version="1"><nd ref="2"/><nd ref="1"/><nd ref="3"/><tag k="highway" v="middle_node_inside"/></way>
</osm>
XML
osmium cat crossing.osm -o crossing.osm.pbf --overwrite
echo '{"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[0,0],[2,0],[2,2],[0,2],[0,0]]]}}' > area.geojson
osmium --version | head -1
show() { echo "== $1"; osmium cat out.osm.pbf -f opl | cut -d' ' -f1 | tr '\n' ' '; osmium cat out.osm.pbf -f opl | grep '^w' | grep -o 'T[^ ]*' | tr '\n' ' '; echo; }
osmium extract --overwrite --strategy=complete_ways --bbox=0,0,2,2 -o out.osm.pbf crossing.osm.pbf; show "complete_ways, box: what build-region uses"
osmium extract --overwrite --strategy=simple --bbox=0,0,2,2 -o out.osm.pbf crossing.osm.pbf; show "simple, box"
osmium extract --overwrite --strategy=simple --polygon=area.geojson -o out.osm.pbf crossing.osm.pbf; show "simple, polygon"
cat crossing.osm.pbf | osmium extract --overwrite --strategy=simple --input-format=pbf --polygon=area.geojson -o out.osm.pbf -; show "simple, polygon, from a stream"
