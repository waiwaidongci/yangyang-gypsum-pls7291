from fastapi import APIRouter
from fastapi.responses import Response

from src.controllers.dependencies import Actor, Admin, Db, Writer
from src.controllers.workstation_csv import package_csv
from src.schemas.workstation import BuildPackageInput, WorkstationRulesInput
from src.services import workstation

router = APIRouter(prefix='/workstation')


@router.get('/rules')
def current_rules(session: Db, actor: Actor):
    rules = workstation.active_rules(session)
    return {"active": rules.as_dict(), "versions": workstation.list_rule_versions(session)}


@router.post('/rules', status_code=201)
def publish_rules(payload: WorkstationRulesInput, session: Db, actor: Admin):
    rules = workstation.publish_rules(session, payload.model_dump(), actor)
    return {"active": rules.as_dict(),
            "versions": workstation.list_rule_versions(session)}


@router.get('/packages')
def packages(session: Db, actor: Actor):
    return workstation.list_packages(session)


@router.post('/packages', status_code=201)
def build_package(payload: BuildPackageInput, session: Db, actor: Writer):
    return workstation.build_package(
        session, payload.run_id, payload.int_bits, actor)


@router.get('/packages/{run_id}')
def download_package(run_id: int, session: Db, actor: Actor):
    return workstation.get_downloadable_package(session, run_id, actor)


@router.get('/packages/{run_id}/export')
def export_package(run_id: int, session: Db, actor: Actor):
    payload = workstation.get_downloadable_package(session, run_id, actor)
    return Response(
        package_csv(payload), media_type='text/csv',
        headers={'Content-Disposition':
                 f'attachment; filename="workstation-package-run-{run_id}-v{payload["rules_version"]}.csv"'})
