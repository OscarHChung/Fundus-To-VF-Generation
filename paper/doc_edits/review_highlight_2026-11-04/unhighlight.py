# Usage: python3 unhighlight.py <read_doc json>  -> writes unhl_batch.json
# Clears ONLY runs whose backgroundColor == the review color (1.0, 0.93, 0.55); anything else is untouched.
import json,sys
d=json.load(open(sys.argv[1])); c=d.get('content',d)
tab=[t for t in c['tabs'] if t['tabProperties']['tabId']=='t.0'][0]
reqs=[]
for el in tab['documentTab']['body']['content']:
    for pe in el.get('paragraph',{}).get('elements',[]):
        bg=pe.get('textRun',{}).get('textStyle',{}).get('backgroundColor',{}).get('color',{}).get('rgbColor')
        if bg and abs(bg.get('red',0)-1.0)<0.01 and abs(bg.get('green',0)-0.93)<0.01 and abs(bg.get('blue',0)-0.55)<0.01:
            reqs.append({"updateTextStyle":{"range":{"startIndex":pe['startIndex'],"endIndex":pe['endIndex'],"tabId":"t.0"},"textStyle":{},"fields":"backgroundColor"}})
json.dump({"requests":reqs,"writeControl":{"requiredRevisionId":c['revisionId']}},open('unhl_batch.json','w'))
print(len(reqs),'runs to clear')
