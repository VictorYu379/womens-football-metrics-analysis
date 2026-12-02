from pathlib import Path
import argparse
import json
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("notebooks",nargs="*",help="Notebook filenames to execute; defaults to all nine in order")
    arguments=parser.parse_args()
    available={path.name:path for path in sorted((ROOT/"notebooks").glob("*.ipynb"))}
    unknown=sorted(set(arguments.notebooks)-set(available))
    if unknown:
        parser.error("Unknown notebooks: "+", ".join(unknown))
    paths=[available[name] for name in sorted(set(arguments.notebooks))] if arguments.notebooks else list(available.values())
    directory=ROOT/"temp/executed_notebooks"
    directory.mkdir(parents=True,exist_ok=True)
    kernel=ROOT/"temp/kernels/atomic-vaep-reproduction"
    kernel.mkdir(parents=True,exist_ok=True)
    (kernel/"kernel.json").write_text(json.dumps(dict(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],display_name="Atomic-VAEP reproduction",language="python")))
    manager=KernelSpecManager(kernel_dirs=[str(kernel.parent)])
    reports=[]
    for path in paths:
        notebook=nbformat.read(path,as_version=4)
        client=NotebookClient(notebook,timeout=14400,kernel_name="atomic-vaep-reproduction",resources={"metadata":{"path":str(ROOT)}})
        client.km=client.create_kernel_manager()
        client.km.kernel_spec_manager=manager
        client.execute()
        nbformat.write(notebook,directory/path.name)
        nbformat.write(notebook,path)
        reports.append(dict(notebook=path.name,cells=len(notebook.cells),executed_code_cells=sum(cell.cell_type=="code" for cell in notebook.cells)))
        print(reports[-1],flush=True)
    report_path=ROOT/"evidence/notebook_execution.json"
    previous=json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else []
    combined={record["notebook"]:record for record in previous+reports}
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps([combined[name] for name in sorted(combined)],indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
