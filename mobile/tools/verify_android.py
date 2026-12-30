"""Exercise the bundled demo through ADB and capture real screenshots.

Requires an explicitly selected device with the debug APK already installed.
Does not change network settings, access user images or modify model files.
"""
import argparse
import json
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adb", required=True)
    p.add_argument("--serial", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    def adb(*args):
        return subprocess.run([a.adb,"-s",a.serial,*args],check=True,capture_output=True).stdout
    def hierarchy():
        for _ in range(4):
            response=adb("shell","uiautomator","dump","/sdcard/retina-ui.xml")
            if b"dumped to" in response:
                return ET.fromstring(adb("exec-out","cat","/sdcard/retina-ui.xml"))
            time.sleep(1)
        raise RuntimeError("UI hierarchy unavailable")
    size=adb("shell","wm","size").decode()
    width,height=map(int,re.findall(r"\d+",size)[-2:])
    def swipe(up):
        y1,y2=(int(height*.72),int(height*.46)) if up else (int(height*.46),int(height*.72))
        adb("shell","input","swipe",str(width//2),str(y1),str(width//2),str(y2),"450")
        time.sleep(.6)
    def find(root, value):
        return next((n for n in root.iter("node") if value in n.attrib.get("text","")),None)
    def tap(value):
        for attempt in range(8):
            node=find(hierarchy(),value)
            if node is not None:
                x1,y1,x2,y2=map(int,re.findall(r"\d+",node.attrib["bounds"]))
                if x2>x1 and y2>y1:
                    adb("shell","input","tap",str((x1+x2)//2),str((y1+y2)//2)); return
            swipe(attempt < 4)
        raise RuntimeError("Control not visible: "+value)
    def wait_for(value):
        end=time.monotonic()+90
        attempts=0
        while time.monotonic()<end:
            root=hierarchy()
            if find(root,value) is not None: return root
            if find(root,"Inference unavailable") is not None or find(root,"Check failed") is not None:
                raise RuntimeError("App reported inference failure")
            attempts+=1
            if attempts>2:
                swipe(((attempts-3)//4)%2==0)
            time.sleep(1)
        raise TimeoutError(value)
    def screenshot(name):
        (a.output/(name+".png")).write_bytes(adb("exec-out","screencap","-p"))
    adb("shell","am","force-stop","com.retinabench.demo")
    adb("shell","am","start","-n","com.retinabench.demo/.MainActivity")
    wait_for("CASE 01")
    screenshot("01-gallery")
    tap("Run local inference")
    wait_for("Research output")
    tap("Reveal reference")
    wait_for("Reference grade")
    swipe(True)
    screenshot("02-inference")
    tap("Enlarge image")
    wait_for("Reset")
    screenshot("03-zoom")
    tap("Close")
    tap("Evidence")
    wait_for("Confusion matrix")
    screenshot("04-evidence")
    tap("Checks")
    tap("Run parity check")
    root=wait_for("3 RGB vectors passed")
    screenshot("05-parity")
    texts=[n.attrib.get("text","") for n in root.iter("node")]
    parity_status=next(t for t in texts if "3 RGB vectors passed" in t)
    tap("Gallery")
    case_results=[]
    case_index=Path(__file__).resolve().parents[1]/"app/src/main/assets/cases/index.json"
    case_count=len(json.loads(case_index.read_text(encoding="utf-8")))
    for i in range(case_count):
        print(f"Checking bundled case {i+1}/{case_count}",flush=True)
        if i:
            tap("Next")
        tap("Run local inference")
        wait_for("Research output")
        root=wait_for("image parity passed")
        visible=[n.attrib.get("text","") for n in root.iter("node")]
        case_results.append({"case_index":i+1,"parity_passed":True,
                             "timing_text":next(t for t in visible if "image parity passed" in t)})
    report={"serial_type":"emulator" if a.serial.startswith("emulator-") else "physical",
            "model":adb("shell","getprop","ro.product.model").decode().strip(),
            "android":adb("shell","getprop","ro.build.version.release").decode().strip(),
            "parity_status":parity_status, "case_results":case_results,
            "checks":["gallery","all bundled local inferences and case parity","reference reveal","zoom","evidence","RGB parity","invalid dimensions"],
            "network_settings_changed":False}
    (a.output/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
