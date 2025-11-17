"""Convert a simplified JSON behavior tree to BehaviorTree.CPP XML format.
This generator uses a simple mapping: nodes become Sequence or Fallback with Action nodes.
"""
import xml.etree.ElementTree as ET
import json
from typing import Dict

def json_to_btcp_xml(tree_json: Dict) -> str:
    # Build a simple BT.CPP XML: <root main_tree_to_execute="MainTree"> <BehaviorTree ID="MainTree"> ... </BehaviorTree> </root>
    root = ET.Element('root')
    main = ET.SubElement(root, 'BehaviorTree', {'ID':'MainTree'})
    # For simplicity, wrap nodes in a Sequence
    seq = ET.SubElement(main, 'Sequence')
    for node in tree_json.get('nodes',[]):
        # create an Action node with the name
        action = ET.SubElement(seq, 'Action', {'ID': node.get('name','Action')})
    # pretty print
    xml_str = ET.tostring(root, encoding='utf-8')
    return xml_str.decode('utf-8')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='infile')
    parser.add_argument('--out', dest='outfile', default='tree.xml')
    args = parser.parse_args()
    with open(args.infile, 'r', encoding='utf-8') as f:
        j = json.load(f)
    xml = json_to_btcp_xml(j)
    with open(args.outfile, 'w', encoding='utf-8') as f:
        f.write(xml)
    print('Wrote', args.outfile)
